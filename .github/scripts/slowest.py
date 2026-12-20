"""Print a JUnit report's totals and slowest tests as a Markdown table (the CI run's summary).

python .github/scripts/slowest.py reports/fast.xml [COUNT]
"""

import sys
import xml.etree.ElementTree as ElementTree


def main(path: str, count: int = 40) -> None:
    cases = list(ElementTree.parse(path).getroot().iter("testcase"))
    times = sorted(
        (
            (float(case.get("time", 0)), f"{case.get('classname')}::{case.get('name')}")
            for case in cases
        ),
        reverse=True,
    )
    total = sum(seconds for seconds, _ in times)
    failed = sum(
        1 for case in cases if case.find("failure") is not None or case.find("error") is not None
    )
    skipped = sum(1 for case in cases if case.find("skipped") is not None)
    print(f"### {path}\n")
    print(f"{len(cases)} tests, {failed} failed, {skipped} skipped, {total:,.0f} s of test time\n")
    print("| Seconds | Test |\n|---:|---|")
    for seconds, name in times[:count]:
        print(f"| {seconds:.1f} | `{name}` |")


if __name__ == "__main__":
    main(sys.argv[1], *(int(argument) for argument in sys.argv[2:]))
