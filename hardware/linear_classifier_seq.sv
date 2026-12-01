// Sequential signed fixed-point classifier, one multiplier
// Same decision as linear_classifier: sum(x_i * w_i) + OFFSET >= 0
// features_flat packs N signed BITS-wide values, feature 0 in the LSBs. Inputs are already quantized in Python
// Accept a sample when start is high and the unit is idle, or on the last MAC cycle of the previous sample
// done pulses and failure updates N cycles later. Latency and initiation interval are both N
// model_constants.svh must be on the include path
module linear_classifier_seq #(
    parameter integer BITS = 16,
    parameter integer N = 16
) (
    input wire clk,
    input wire rst,
    input wire start,
    input wire [N*BITS-1:0] features_flat,
    output reg failure,
    output reg done
);
`include "model_constants.svh"
    // width of the 0 .. N-1 step counter
    localparam integer IDX_W = (N <= 2) ? 1 : $clog2(N);

    // features_q and weights_q shift. acc is the int64 running sum
    reg [N*BITS-1:0] features_q;
    reg [N*BITS-1:0] weights_q;
    reg signed [63:0] acc;
    reg [IDX_W-1:0] idx;
    reg busy;

    // constant weights, packed so the start load is wiring and does not need a mux
    wire [N*BITS-1:0] weight_word;
    genvar gi;
    generate
        for (gi = 0; gi < N; gi = gi + 1) begin : weight_pack
            assign weight_word[gi*BITS +: BITS] = weight_at(gi);
        end
    endgenerate

    // multiply the LSB lane, then shift the next pair down
    wire signed [BITS-1:0] x_now = $signed(features_q[BITS-1:0]);
    wire signed [BITS-1:0] w_now = $signed(weights_q[BITS-1:0]);

    // BITS x BITS product, then sign-extend to 64
    wire signed [2*BITS-1:0] x_mul = {{BITS{x_now[BITS-1]}}, x_now};
    wire signed [2*BITS-1:0] w_mul = {{BITS{w_now[BITS-1]}}, w_now};
    wire signed [2*BITS-1:0] product_narrow = x_mul * w_mul;
    wire signed [63:0] product = {{(64 - 2*BITS){product_narrow[2*BITS-1]}}, product_narrow};
    wire signed [63:0] sum = acc + product;

    always @(posedge clk) begin
        if (rst) begin
            // sync reset, active-high
            features_q <= '0;
            weights_q <= '0;
            acc <= 64'sd0;
            idx <= '0;
            busy <= 1'b0;
            done <= 1'b0;
            failure <= 1'b0;
        end else if (busy && idx == N - 1) begin
            // last step: register sum >= 0 and pulse done. start here takes the next sample
            failure <= (sum >= 0);
            done <= 1'b1;
            if (start) begin
                features_q <= features_flat;
                weights_q <= weight_word;
                acc <= OFFSET;
                idx <= '0;
                busy <= 1'b1;
            end else begin
                busy <= 1'b0;
            end
        end else if (busy) begin
            // shift the next feature and weight into the low BITS
            acc <= sum;
            features_q <= features_q >> BITS;
            weights_q <= weights_q >> BITS;
            idx <= idx + 1'b1;
            done <= 1'b0;
        end else if (start) begin
            // idle and start: load features, weights, and OFFSET
            features_q <= features_flat;
            weights_q <= weight_word;
            acc <= OFFSET;
            idx <= '0;
            busy <= 1'b1;
            done <= 1'b0;
        end else begin
            // drop the one-cycle done pulse
            done <= 1'b0;
        end
    end
endmodule
