"""Validation-only Gradio sample demonstration.

Loads the exact frozen 16-feature logistic classifier from plain JSON
(`reports/frozen_model_params.json`) and verifies its coefficient SHA-256
against `reports/freeze.json`. No pickle/joblib files are loaded and no test
rows are exposed
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.secom_io import load_secom
from src.fixed_point import make_fixed_model, quantize, quantized_linear_predict
from src.frozen_model import load_frozen_model
from src.model_evaluation import evaluate_at_threshold

freeze_path = ROOT / 'reports' / 'freeze.json'
params_path = ROOT / 'reports' / 'frozen_model_params.json'
freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
chosen = freeze['chosen_classifier']
model = load_frozen_model(params_path, freeze_path)
prep = model

X, y, _ = load_secom(ROOT / 'data/raw/secom.zip')
split = pd.read_csv(ROOT / 'reports/split_assignments.csv')
validation_rows = split.loc[split['split'] == 'validation', 'row_index'].to_numpy()
train_rows = split.loc[split['split'] == 'train', 'row_index'].to_numpy()

threshold_frozen = float(model.threshold)
model_sha256 = model.hash_digest()
model_source = 'original frozen classifier (plain-JSON parameters, SHA-256 verified)'
train_x = prep.transform(X.iloc[train_rows])
specs = {b: make_fixed_model(model, train_x, b, threshold_frozen) for b in (8, 12, 16)}

disclaimer = (
    f'Model: original frozen classifier (`reports/frozen_model_params.json`), '
    f'coefficient SHA-256 `{model_sha256[:16]}…` verified against `reports/freeze.json`.'
)


def predict(validation_position, threshold):
    idx = int(validation_rows[int(validation_position)])
    input_x = prep.transform(X.iloc[[idx]])
    score = float(model.predict_proba(input_x)[0, 1])
    quantized = {}
    for b, spec in specs.items():
        qx = quantize(input_x, b, spec['xfrac'])
        fail = bool(quantized_linear_predict(qx, spec['weights'], spec['offset'])[0])
        quantized[str(b) + '-bit'] = 'Fail' if fail else 'Pass'
    return {
        'Model': model_source,
        'Dataset row': idx,
        'Reference label': 'Fail' if int(y.iloc[idx]) else 'Pass',
        'Float failure score': round(score, 5),
        'User-adjusted float prediction': 'Fail' if score >= threshold else 'Pass',
        'Float prediction at frozen threshold': 'Fail' if score >= threshold_frozen else 'Pass',
        'Original model threshold': threshold_frozen,
        'Python fixed-point predictions at ORIGINAL frozen threshold': quantized,
        'Note': (
            'Fixed-point results come from the bit-accurate Python integer model. We did not run the RTL for these. '
            'RTL agreement is reported in reports/step4_quantization.csv. Quantized predictions use the frozen '
            'threshold. The interactive slider does not change them. Validation data only.'
        ),
    }

# we cache the validation scores so moving the threshold does not refit the model
val_x = prep.transform(X.iloc[validation_rows])
val_y = y.iloc[validation_rows].to_numpy()
val_scores = model.predict_proba(val_x)[:, 1]
reports = ROOT / 'reports'
hardware = pd.read_csv(reports / 'step7_sequential_mac.csv')


def sample_choices(kind):
    positions = np.arange(len(validation_rows))
    if kind != 'All':
        positions = positions[val_y == int(kind == 'Fail')]
    return [(f'{i} (row {validation_rows[i]})', int(i)) for i in positions]


def filter_status(kind):
    count = len(sample_choices(kind))
    label = 'validation samples' if kind == 'All' else f'validation samples labeled {kind}'
    return f'**Showing {count} {label}.** The first matching sample is selected automatically.'


def change_filter(kind, threshold):
    # first matching row, so the result changes with the filter
    choices = sample_choices(kind)
    if not choices:
        return gr.update(choices=[], value=None), filter_status(kind), '', '', pd.DataFrame(), pd.DataFrame()
    position = choices[0][1]
    return (gr.update(choices=choices, value=position), filter_status(kind),
            *show_sample(position, threshold))


def show_sample(position, threshold):
    if position is None:
        return '', '', pd.DataFrame(), pd.DataFrame()
    result = predict(position, threshold)
    actual = result['Reference label']
    predicted = result['User-adjusted float prediction']
    score = float(val_scores[int(position)])
    correct = actual == predicted
    summary = (f"**Validation row {result['Dataset row']}** · "
               f"{'Correct' if correct else 'Incorrect'} prediction")

    # the score stays put for a sample. Only the threshold changes
    reason = ('at or above' if score >= threshold else 'below')
    color = '#b42318' if predicted == 'Fail' else '#167347'
    bar_color = '#e28a28'
    score_html = f"""
    <div style="border:1px solid #dedede;border-radius:10px;padding:18px 20px;">
      <div style="display:flex;flex-wrap:wrap;gap:22px;align-items:center;">
        <div style="flex:1;min-width:180px;">
          <div style="font-size:13px;color:#666;">Predicted result</div>
          <div style="font-size:30px;font-weight:700;color:{color};">{predicted.upper()}</div>
          <div style="font-size:13px;color:#666;">Actual: {actual}</div>
        </div>
        <div style="flex:1;min-width:180px;">
          <div style="font-size:13px;color:#666;">Failure score</div>
          <div style="font-size:30px;font-weight:700;">{score:.1%}</div>
          <div style="font-size:13px;color:#666;">Decision threshold: {threshold:.2f}</div>
        </div>
      </div>
      <div style="position:relative;margin-top:18px;padding-top:12px;">
        <div style="background:#e8e8e8;height:12px;border-radius:6px;overflow:hidden;">
          <div style="width:{score * 100:.2f}%;background:{bar_color};height:100%;"></div>
        </div>
        <div style="position:absolute;left:{threshold * 100:.2f}%;top:6px;height:24px;border-left:3px solid #333;"></div>
        <div style="display:flex;justify-content:space-between;margin-top:8px;font-size:12px;color:#666;">
          <span>0%</span><span>Black marker = threshold</span><span>100%</span>
        </div>
      </div>
      <p style="margin:12px 0 0;font-size:14px;">
        Failure score {score:.2f} is {reason} the threshold {threshold:.2f},
        so the prediction is <b>{predicted}</b>.
      </p>
      <p style="margin:5px 0 0;font-size:12px;color:#666;">
        Model scores are not calibrated failure probabilities.
      </p>
    </div>
    """

    frozen_pred = result['Float prediction at frozen threshold']
    rows = [['Float (slider)', threshold, predicted],
            ['Float (frozen)', threshold_frozen, frozen_pred]]
    for name, pred in result['Python fixed-point predictions at ORIGINAL frozen threshold'].items():
        rows.append([name, threshold_frozen, pred])
    comparison = pd.DataFrame(rows, columns=['Method', 'Threshold', 'Prediction'])
    idx = result['Dataset row']
    sensors = pd.DataFrame({
        'Sensor': chosen['selected_features'],
        'Raw value': X.iloc[idx][chosen['selected_features']].to_numpy(),
        'Model input': np.round(val_x[int(position)], 4),
    })
    return summary, score_html, comparison, sensors


def validation_metrics(threshold):
    escape_cost = freeze['cost_assumptions']['escaped_failure']
    false_alarm_cost = freeze['cost_assumptions']['false_alarm']
    m = evaluate_at_threshold(val_y, val_scores, threshold,
                              escape_cost=escape_cost, false_alarm_cost=false_alarm_cost)
    summary = (f"### Failure Recall: {m['failure_recall']:.1%} | "
               f"False alarm rate: {m['false_positive_rate']:.1%} | "
               f"Screening cost: {m['screening_cost']}\n"
               f"Caught failures: {m['tp']} · Escaped failures: {m['fn']} · "
               f"False alarms: {m['fp']}")

    fig, ax = plt.subplots(figsize=(4.5, 3.5), layout='constrained')
    matrix = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > matrix.max()/2 else 'black')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Pass', 'Fail'],
           yticklabels=['Pass', 'Fail'], xlabel='Predicted', ylabel='Actual')
    plt.close(fig)

    # validation scores from the model loaded in the demo
    thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    results = [evaluate_at_threshold(val_y, val_scores, float(t),
               escape_cost=escape_cost, false_alarm_cost=false_alarm_cost)
               for t in thresholds]
    recalls = [r['failure_recall'] for r in results]
    alarm_rates = [r['false_positive_rate'] for r in results]
    costs = [r['screening_cost'] for r in results]

    tradeoff, left = plt.subplots(figsize=(7, 3.8), layout='constrained')
    left.plot(thresholds, recalls, marker='.', label='Failure recall')
    left.plot(thresholds, alarm_rates, marker='.', label='False alarm rate')
    left.set(xlabel='Classification threshold', ylabel='Rate', ylim=(-0.03, 1.03),
             xlim=(0.05, 0.95))
    left.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    left.grid(alpha=0.2)
    right = left.twinx()
    right.plot(thresholds, costs, linestyle='--', color='tab:gray', label='Screening cost')
    right.set_ylabel('Screening cost (illustrative units)')
    left.axvline(float(threshold), color='black', linestyle=':', alpha=0.7,
                 label=f'Selected: {threshold:.2f}')
    lines1, labels1 = left.get_legend_handles_labels()
    lines2, labels2 = right.get_legend_handles_labels()
    left.legend(lines1 + lines2, labels1 + labels2, loc='upper center',
                bbox_to_anchor=(0.5, 1.22), ncol=2, fontsize=8)
    plt.close(tradeoff)

    # this describes the chosen threshold. We do not claim it is optimal
    note = ('Lower thresholds tend to catch more failures but flag more passing parts. '
            'Higher thresholds reduce false alarms but can miss more failures. '
            f'The cost uses {escape_cost} per escaped failure and '
            f'{false_alarm_cost} per false alarm. '
            'All values above are calculated on the validation split of the frozen model.')
    return summary, fig, tradeoff, note


def hardware_view(features):
    rows = hardware[hardware['features'] == int(features)].copy()
    fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    for name, group in rows.groupby('architecture'):
        group = group.sort_values('bits')
        ax.plot(group['bits'], group['area_um2'], marker='o', label=name)
    ax.set(xticks=[8, 12, 16], xlabel='Bit width', ylabel='Area (µm²)')
    ax.legend()
    ax.grid(alpha=0.2)
    plt.close(fig)
    table = rows[['architecture', 'bits', 'area_um2', 'throughput_msps',
                  'latency_cycles', 'agreement_with_float', 'screening_cost']].copy()
    table['agreement_with_float'] *= 100
    table.columns = ['Architecture', 'Bits', 'Area (µm²)', 'Throughput (MSPS)',
                     'Latency (cycles)', 'Float agreement (%)', 'Cost']
    return fig, table.round(2)


with gr.Blocks(title='SECOM Yield Screening Demo') as demo:
    gr.Markdown('# SECOM Yield Screening\nValidation demo for the semiconductor yield project.')
    gr.Markdown('**Frozen model:** Live predictions use the original classifier parameters from '
                '`reports/frozen_model_params.json` (SHA-256 verified). Validation samples only.')
    with gr.Tab('Sample prediction'):
        with gr.Row():
            kind = gr.Radio(['All', 'Pass', 'Fail'], value='All', label='Filter samples by true label')
            index = gr.Dropdown(choices=sample_choices('All'), value=0,
                                label='Validation sample')
            threshold = gr.Slider(0.05, 0.95, value=threshold_frozen, step=0.05,
                                  label='Float threshold')
        filter_note = gr.Markdown(filter_status('All'))
        button = gr.Button('Predict', variant='primary')
        summary = gr.Markdown()
        score = gr.HTML()
        comparison = gr.Dataframe(label='Prediction comparison', interactive=False)
        gr.Markdown('Fixed-point predictions use the frozen threshold. The slider does not change them. '
                    'These are Python integer predictions. We did not run a live RTL simulation.')
        sensors = gr.Dataframe(label='Selected sensors (model inputs are imputed and scaled)', interactive=False)
        kind.change(change_filter, [kind, threshold],
                    [index, filter_note, summary, score, comparison, sensors])
        button.click(show_sample, [index, threshold], [summary, score, comparison, sensors])
        index.change(show_sample, [index, threshold], [summary, score, comparison, sensors])
        threshold.change(show_sample, [index, threshold], [summary, score, comparison, sensors])
        demo.load(show_sample, [index, threshold], [summary, score, comparison, sensors])
    with gr.Tab('Validation performance'):
        gr.Markdown('### Frozen Model (Validation)\nExplore the trade-off between escaped failures and false alarms. '
                    'Cost = 10 × escaped failures + false alarms (illustrative units).')
        sweep = gr.Slider(0.05, 0.95, value=threshold_frozen, step=0.05, label='Float threshold')
        metrics = gr.Markdown()
        with gr.Row():
            confusion = gr.Plot(label='Validation confusion matrix')
            tradeoff = gr.Plot(label='Threshold trade-off')
        explanation = gr.Markdown()
        sweep.change(validation_metrics, sweep, [metrics, confusion, tradeoff, explanation])
        demo.load(validation_metrics, sweep, [metrics, confusion, tradeoff, explanation])
        gr.Markdown('### Saved Model Comparison Curves\nThese figures are from the Step 3 model comparison on validation.')
        with gr.Row():
            gr.Image(value=str(reports / 'figures/step3_roc_curves.png'), label='ROC curves', interactive=False)
            gr.Image(value=str(reports / 'figures/step3_precision_recall.png'), label='Precision-recall curves', interactive=False)
    with gr.Tab('Hardware comparison'):
        gr.Markdown('### Saved Hardware Results\nCompare parallel and sequential MAC implementations. '
                    'The frozen classifier uses 16 sensors and 12 bits. These are reported synthesis and validation results. We did not take them from a live measurement.')
        features = gr.Radio([8, 16, 32], value=16, label='Feature count')
        area = gr.Plot(label='Area by bit width')
        hw_table = gr.Dataframe(label='Hardware results', interactive=False)
        features.change(hardware_view, features, [area, hw_table])
        demo.load(hardware_view, features, [area, hw_table])
    with gr.Tab('About'):
        gr.Markdown(disclaimer)
        gr.Markdown('### Project Pipeline\n'
                    'SECOM sensor data → imputation and scaling → feature selection → '
                    'logistic regression → fixed-point classifier → RTL.\n\n'
                    'The data has 939 training, 314 validation and 314 test rows. '
                    'Only validation rows are available in this demo. The selected classifier '
                    'uses 16 sensors and a frozen threshold of 0.50. '
                    'The demo does not change the frozen configuration or run the held-out test.')

if __name__ == '__main__':
    demo.launch()
