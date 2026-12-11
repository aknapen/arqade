`timescale 1ns/1ps

// Replays the golden vectors of make_vectors.py (syndromes.mem, expected.mem,
// tb_params.svh in the working folder) through the generated `arqade` module
// and compares each block's outputs with the Python model's.
module tb_arqade;
    `include "tb_params.svh"

    logic clk      = 1'b0;
    logic rstn     = 1'b0;
    logic valid_in = 1'b0;
    logic [TB_NUM_SYNDROMES-1:0] syndrome_in = '0;

    wire                          ready_out;
    wire                          valid_out;
    wire                          complex_out;
    wire [TB_NUM_OBSERVABLES-1:0] corrections_out;

    arqade dut (
        .clk(clk),
        .rstn(rstn),
        .syndrome_in(syndrome_in),
        .valid_in(valid_in),
        .ready_out(ready_out),
        .valid_out(valid_out),
        .complex_out(complex_out),
        .corrections_out(corrections_out)
    );

    always #5 clk = ~clk;

    logic [TB_NUM_SYNDROMES-1:0] syndromes [0:TB_NUM_BLOCKS*TB_NUM_ROUNDS-1];
    // {complex_out, corrections_out} of each block
    logic [TB_NUM_OBSERVABLES:0] expected  [0:TB_NUM_BLOCKS-1];

    integer checked = 0;
    integer errors  = 0;

    // Check each block's outputs as valid_out pulses
    always @(posedge clk) begin
        if (rstn && valid_out) begin
            if (checked >= TB_NUM_BLOCKS) begin
                errors = errors + 1;
                $display("ERROR: valid_out after the last block");
            end
            else if ({complex_out, corrections_out} !== expected[checked]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH block %0d: got complex=%b corrections=%b, expected complex=%b corrections=%b",
                             checked, complex_out, corrections_out,
                             expected[checked][TB_NUM_OBSERVABLES],
                             expected[checked][TB_NUM_OBSERVABLES-1:0]);
            end
            checked = checked + 1;
        end
    end

    // Send every round, one at a time, as soon as the module is ready
    initial begin
        $readmemb("syndromes.mem", syndromes);
        $readmemb("expected.mem", expected);
        repeat (3) @(negedge clk);
        rstn = 1'b1;
        for (int i = 0; i < TB_NUM_BLOCKS*TB_NUM_ROUNDS; i++) begin
            @(negedge clk);
            while (!ready_out) @(negedge clk);
            valid_in    = 1'b1;
            syndrome_in = syndromes[i];
            @(negedge clk);
            valid_in    = 1'b0;
        end
        wait (checked >= TB_NUM_BLOCKS);
        // Long enough to catch a stray valid_out
        repeat (2*TB_NUM_STAGES + 4) @(negedge clk);
        if (errors == 0)
            $display("PASS: %0d blocks match the Python model", checked);
        else
            $display("FAIL: %0d errors in %0d blocks", errors, checked);
        $finish;
    end

    initial begin
        #(64'd20 * (TB_NUM_STAGES + 4) * (TB_NUM_BLOCKS*TB_NUM_ROUNDS + 10));
        $display("FAIL: timeout after %0d of %0d blocks", checked, TB_NUM_BLOCKS);
        $finish;
    end
endmodule
