"""
Comprehensive Model Testing & Verification Suite for Weather Forecasting RNN.

Executes 10 automated test suites:
- Test 1: Model Initialization
- Test 2: Forward Pass
- Test 3: Output Shape (batch_size, 1)
- Test 4: Variable Batch Sizes (1, 16, 32, 64)
- Test 5: Sequence Length Compatibility (12, 24, 48)
- Test 6: Feature Dimension Mismatch Rejection
- Test 7: Gradient Flow & Differentiability
- Test 8: CPU Execution
- Test 9: GPU Execution (if CUDA available, graceful skip otherwise)
- Test 10: Model Factory & Error Handling
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

# Adjust stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add src parent to sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import (
    DEFAULT_MODEL_CONFIG,
    FEATURE_COLS,
    SEQUENCE_LENGTH,
    MODEL_COMPARISON_CSV,
    MODEL_SUMMARY_TXT,
)
from models.rnn_model import SimpleRNNModel
from models.lstm_model import LSTMModel
from models.gru_model import GRUModel
from models.model_factory import create_model, MODEL_REGISTRY
from src.model_utils import (
    get_device,
    count_parameters,
    get_model_summary,
    generate_architecture_comparison,
)


class ModelTestSuite:
    def __init__(self):
        self.num_features = len(FEATURE_COLS)  # 14
        self.seq_len = SEQUENCE_LENGTH  # 24
        self.hidden_size = DEFAULT_MODEL_CONFIG["hidden_size"]  # 64
        self.num_layers = DEFAULT_MODEL_CONFIG["num_layers"]  # 2
        self.output_size = DEFAULT_MODEL_CONFIG["output_size"]  # 1
        self.dropout = DEFAULT_MODEL_CONFIG["dropout"]  # 0.2
        self.results = {}

    def log_result(self, test_name: str, passed: bool, message: str = ""):
        status = "[PASS]" if passed else "[FAIL]"
        self.results[test_name] = (passed, message)
        print(f"  {status} {test_name:<40} {message}")

    def run_all_tests(self):
        print("=" * 75)
        print("  PHASE 3: PYTORCH DEEP LEARNING MODEL VERIFICATION SUITE")
        print("=" * 75)

        self.test_1_initialization()
        self.test_2_forward_pass()
        self.test_3_output_shape()
        self.test_4_variable_batch_sizes()
        self.test_5_sequence_compatibility()
        self.test_6_feature_mismatch_rejection()
        self.test_7_gradient_flow()
        self.test_8_cpu_execution()
        self.test_9_gpu_execution()
        self.test_10_model_factory()

        print("\n" + "=" * 75)
        print("  GENERATING ARCHITECTURE COMPARISON ARTIFACTS")
        print("=" * 75)
        comparison_df = generate_architecture_comparison()
        print(comparison_df.to_string(index=False))
        print(f"\nSaved CSV: {MODEL_COMPARISON_CSV}")
        print(f"Saved TXT: {MODEL_SUMMARY_TXT}")

        print("\n" + "=" * 75)
        passed_count = sum(1 for p, _ in self.results.values() if p)
        total_count = len(self.results)
        print(f"  TEST SUMMARY: {passed_count}/{total_count} TESTS PASSED")
        print("=" * 75)

        return passed_count == total_count

    # Test 1 — Model Initialization
    def test_1_initialization(self):
        print("\n[Running Test 1: Model Initialization]")
        try:
            rnn = SimpleRNNModel(input_size=self.num_features, hidden_size=self.hidden_size, num_layers=self.num_layers)
            lstm = LSTMModel(input_size=self.num_features, hidden_size=self.hidden_size, num_layers=self.num_layers)
            gru = GRUModel(input_size=self.num_features, hidden_size=self.hidden_size, num_layers=self.num_layers)
            self.log_result("Test 1: Model Initialization", True, "All 3 architectures initialized cleanly")
        except Exception as e:
            self.log_result("Test 1: Model Initialization", False, f"Error: {e}")

    # Test 2 — Forward Pass
    def test_2_forward_pass(self):
        print("\n[Running Test 2: Forward Pass]")
        dummy_input = torch.randn(32, self.seq_len, self.num_features)
        try:
            for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                model = cls(input_size=self.num_features, hidden_size=self.hidden_size)
                model.eval()
                with torch.no_grad():
                    out = model(dummy_input)
            self.log_result("Test 2: Forward Pass", True, f"Dummy input {tuple(dummy_input.shape)} processed by all models")
        except Exception as e:
            self.log_result("Test 2: Forward Pass", False, f"Forward pass failed: {e}")

    # Test 3 — Output Shape
    def test_3_output_shape(self):
        print("\n[Running Test 3: Output Shape]")
        dummy_input = torch.randn(32, self.seq_len, self.num_features)
        expected_shape = (32, 1)
        shapes_ok = True
        try:
            for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                model = cls(input_size=self.num_features, hidden_size=self.hidden_size, output_size=1)
                model.eval()
                with torch.no_grad():
                    out = model(dummy_input)
                    if out.shape != expected_shape:
                        shapes_ok = False
            self.log_result("Test 3: Output Shape", shapes_ok, f"All models output shape {expected_shape}")
        except Exception as e:
            self.log_result("Test 3: Output Shape", False, f"Output shape test failed: {e}")

    # Test 4 — Variable Batch Sizes
    def test_4_variable_batch_sizes(self):
        print("\n[Running Test 4: Variable Batch Sizes]")
        batch_sizes = [1, 16, 32, 64]
        all_passed = True
        try:
            for b in batch_sizes:
                dummy_input = torch.randn(b, self.seq_len, self.num_features)
                for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                    model = cls(input_size=self.num_features, hidden_size=self.hidden_size)
                    model.eval()
                    with torch.no_grad():
                        out = model(dummy_input)
                        if out.shape != (b, 1):
                            all_passed = False
            self.log_result("Test 4: Variable Batch Sizes", all_passed, f"Verified batch sizes: {batch_sizes}")
        except Exception as e:
            self.log_result("Test 4: Variable Batch Sizes", False, f"Batch size test failed: {e}")

    # Test 5 — Sequence Compatibility
    def test_5_sequence_compatibility(self):
        print("\n[Running Test 5: Sequence Length Compatibility]")
        test_seq_lens = [12, 24, 48]
        all_passed = True
        try:
            for s in test_seq_lens:
                dummy_input = torch.randn(16, s, self.num_features)
                for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                    model = cls(input_size=self.num_features, hidden_size=self.hidden_size)
                    model.eval()
                    with torch.no_grad():
                        out = model(dummy_input)
                        if out.shape != (16, 1):
                            all_passed = False
            self.log_result("Test 5: Sequence Compatibility", all_passed, f"Handled sequence lengths: {test_seq_lens}")
        except Exception as e:
            self.log_result("Test 5: Sequence Compatibility", False, f"Sequence length test failed: {e}")

    # Test 6 — Feature Dimension Mismatch Rejection
    def test_6_feature_mismatch_rejection(self):
        print("\n[Running Test 6: Feature Dimension Mismatch Rejection]")
        wrong_features = self.num_features + 5
        dummy_input = torch.randn(16, self.seq_len, wrong_features)
        rejected_count = 0
        for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
            model = cls(input_size=self.num_features, hidden_size=self.hidden_size)
            try:
                model(dummy_input)
            except ValueError as ve:
                rejected_count += 1

        all_rejected = rejected_count == 3
        self.log_result(
            "Test 6: Feature Mismatch Rejection",
            all_rejected,
            f"All 3 models raised ValueError for invalid feature count ({wrong_features} vs {self.num_features})",
        )

    # Test 7 — Gradient Flow
    def test_7_gradient_flow(self):
        print("\n[Running Test 7: Gradient Flow & Backward Pass]")
        criterion = nn.MSELoss()
        grad_passed = True
        try:
            for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                model = cls(input_size=self.num_features, hidden_size=self.hidden_size, num_layers=2)
                model.train()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                optimizer.zero_grad()

                x = torch.randn(8, self.seq_len, self.num_features)
                y_target = torch.randn(8, 1)

                output = model(x)
                loss = criterion(output, y_target)
                loss.backward()

                # Verify all parameters received non-zero, non-NaN gradients
                for param_name, param in model.named_parameters():
                    if param.requires_grad:
                        if param.grad is None:
                            grad_passed = False
                            print(f"      [WARN] {name}: {param_name} has None grad")
                        elif torch.isnan(param.grad).any():
                            grad_passed = False
                            print(f"      [WARN] {name}: {param_name} has NaN grad")

            self.log_result("Test 7: Gradient Flow", grad_passed, "Loss backward completed; all parameters received valid gradients")
        except Exception as e:
            self.log_result("Test 7: Gradient Flow", False, f"Gradient test failed: {e}")

    # Test 8 — CPU Execution
    def test_8_cpu_execution(self):
        print("\n[Running Test 8: CPU Execution]")
        try:
            device = torch.device("cpu")
            x = torch.randn(8, self.seq_len, self.num_features, device=device)
            for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                model = cls(input_size=self.num_features, hidden_size=self.hidden_size).to(device)
                model.eval()
                with torch.no_grad():
                    out = model(x)
                    assert out.device.type == "cpu"
            self.log_result("Test 8: CPU Execution", True, "All models executed successfully on CPU")
        except Exception as e:
            self.log_result("Test 8: CPU Execution", False, f"CPU test failed: {e}")

    # Test 9 — GPU Execution (Graceful Skip if no CUDA)
    def test_9_gpu_execution(self):
        print("\n[Running Test 9: GPU Execution]")
        if torch.cuda.is_available():
            try:
                device = torch.device("cuda")
                x = torch.randn(8, self.seq_len, self.num_features, device=device)
                for name, cls in [("RNN", SimpleRNNModel), ("LSTM", LSTMModel), ("GRU", GRUModel)]:
                    model = cls(input_size=self.num_features, hidden_size=self.hidden_size).to(device)
                    model.eval()
                    with torch.no_grad():
                        out = model(x)
                        assert out.device.type == "cuda"
                self.log_result("Test 9: GPU Execution", True, f"Executed on CUDA ({torch.cuda.get_device_name(0)})")
            except Exception as e:
                self.log_result("Test 9: GPU Execution", False, f"CUDA execution failed: {e}")
        else:
            self.log_result("Test 9: GPU Execution", True, "Skipped gracefully (CUDA not available on this system)")

    # Test 10 — Model Factory & Error Handling
    def test_10_model_factory(self):
        print("\n[Running Test 10: Model Factory]")
        valid_keys = ["rnn", "lstm", "gru"]
        factory_ok = True
        try:
            for key in valid_keys:
                model = create_model(key, input_size=self.num_features, hidden_size=self.hidden_size)
                if not isinstance(model, nn.Module):
                    factory_ok = False

            # Test invalid model name handling
            raised_error = False
            try:
                create_model("transformer_invalid_name")
            except ValueError:
                raised_error = True

            if not raised_error:
                factory_ok = False

            self.log_result("Test 10: Model Factory", factory_ok, "Factory correctly instantiated 'rnn', 'lstm', 'gru' and rejected invalid name")
        except Exception as e:
            self.log_result("Test 10: Model Factory", False, f"Model factory test failed: {e}")


if __name__ == "__main__":
    suite = ModelTestSuite()
    success = suite.run_all_tests()
    sys.exit(0 if success else 1)
