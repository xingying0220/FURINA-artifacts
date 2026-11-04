import sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from prepare_sft_data_t3 import SYS_A4_VOTES
print("ARITY", "ARITY EFFECT" in SYS_A4_VOTES)
print("INTENT", "INTENT MODIFIER" in SYS_A4_VOTES)
print("ZEROVOTE_NEW", "negative evidence" in SYS_A4_VOTES)
print("len", len(SYS_A4_VOTES))
