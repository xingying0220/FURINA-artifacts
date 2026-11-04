"""测试 extract_json 修复是否能解析诊断中发现的失败案例"""
import json, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from eval_student_pipeline import extract_json

# Case 1: A3 missing final } (Q79145085)
a3_output = '{"critiques": {"A": {"score": 2, "concern": "Fails to demonstrate the required round-trip conversion back to JSON, only showing the XML generation step."}, "B": {"score": 4, "concern": "Values are converted to strings during the round-trip, losing original data types like integers."}}'
result = extract_json(a3_output)
print(f"Case 1 (missing 1 brace): {result}")

# Case 2: A3 truncated mid-string (Q79065256)
a3_output2 = '{"critiques": {"A": {"score": 1, "concern": "Formula contains syntax errors and invalid XLOOKUP usage; does not solve the problem."}, "B": {"score": 1, "concern": "References wrong cell (J2) and hardcoded range (B3:F7) that do not match the question layout."}, "C": {"score": 4, "concern": "TRANSPOSE of a single row returns a column, not the horizontal range G3:G6 requested."}, "D": {"score": 2, "concern": "XLOOKUP returns a single value, not the array of row values needed for transposition."}, "'
result2 = extract_json(a3_output2)
print(f"Case 2 (truncated mid-string): {result2}")

# Case 3: Normal complete JSON should still work
good = '{"critiques": {"A": {"score": 3, "concern": "none"}}}'
result3 = extract_json(good)
print(f"Case 3 (normal): {result3}")

# Case 4: A2 pretty-printed JSON
a2_output = """{
  "examinations": {
    "A": {
      "code_verifiable": "pass",
      "issues": [
        "Suggests bad pattern",
        "Claims cursor issue"
      ],
      "version_consistency": "N/A"
    }
  }
}"""
result4 = extract_json(a2_output)
print(f"Case 4 (pretty-printed A2): {result4}")
