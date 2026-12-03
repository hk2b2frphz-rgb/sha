"""Small deterministic pump example. Illustrative cases, not measured plant outcomes."""
from fractions import Fraction

# rising, available, downstream spare capacity, shift, started
history = []
for spare, starts, total in [(True, 16, 20), (False, 3, 12)]:
    history.extend((True, True, spare, i % 2, i < starts) for i in range(total))
history.extend([(True, False, True, 0, False)] * 24)
eligible = [r for r in history if r[0] and r[1]]
def rate(group):
    return Fraction(sum(r[4] for r in group), len(group))
def gap(column):
    return abs(rate([r for r in eligible if r[column]]) - rate([r for r in eligible if not r[column]]))
candidate = max((2, 3), key=gap)
assert candidate == 2
for spare in (True, False):
    group = [r for r in eligible if r[candidate] == spare]
    action = "normal" if rate(group) >= .5 else "review"
    print("spare capacity", spare, "started", sum(r[4] for r in group), "/", len(group), action)
    assert action == ("normal" if spare else "review")
def decide(spare, mandatory):
    if mandatory and not spare:
        return "withhold", "confirmed downstream capacity requirement not met"
    matching = [r for r in eligible if r[candidate] == spare]
    return ("normal" if rate(matching) >= .5 else "review"), f"historical start rate {rate(matching)}"

for spare, mandatory in [(True, False), (False, False), (False, True)]:
    print(spare, mandatory, decide(spare, mandatory))
assert decide(False, True)[0] == "withhold"

