"""Character ranges of original values delivered in one investigation snapshot."""


class ReadCoverage:
    def __init__(self):
        self.values = {}

    def observe(self, observation):
        # Search snippets may come from derived projections. Only range reads
        # and original user-message previews supply authoritative coordinates.
        text = observation.get("text", observation.get("content"))
        total = observation.get("total_chars")
        start = observation.get("start", 0)
        if not isinstance(text, str) or type(total) is not int or not 0 <= start <= start + len(text) <= total:
            return False
        evidence_id = observation["evidence_id"]
        value = self.values.setdefault(evidence_id, {"total_chars": total, "ranges": []})
        if value["total_chars"] != total:
            return False
        end = start + len(text)
        if start != end or total == 0:
            ranges = []
            for left, right in sorted([*value["ranges"], (start, end)]):
                if ranges and left <= ranges[-1][1]:
                    ranges[-1] = (ranges[-1][0], max(right, ranges[-1][1]))
                else:
                    ranges.append((left, right))
            value["ranges"] = ranges
        return value["ranges"] == [(0, total)] and observation.get("complete") is not False

    def for_citations(self, evidence_ids):
        return {key: {"total_chars": self.values[key]["total_chars"],
                      "ranges": [list(span) for span in self.values[key]["ranges"]]}
                for key in sorted(evidence_ids & self.values.keys())}


def verified_ranges(reads, evidence_id, total):
    """Validate exported coordinates against the exact selected journal value."""
    value = reads.get(evidence_id) if isinstance(reads, dict) else None
    if not isinstance(value, dict) or type(value.get("total_chars")) is not int or value["total_chars"] != total:
        return []
    ranges = value.get("ranges")
    if not isinstance(ranges, list):
        return []
    previous = -1
    for span in ranges:
        if (not isinstance(span, list) or len(span) != 2 or any(type(index) is not int for index in span)
                or not 0 <= span[0] <= span[1] <= total or span[0] <= previous
                or (span[0] == span[1] and total != 0)):
            return []
        previous = span[1]
    return ranges


def quote_in_ranges(text, quote, ranges):
    return any(text.find(quote, start, end) != -1 for start, end in ranges)
