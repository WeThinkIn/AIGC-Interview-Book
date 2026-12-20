from collections import Counter


class Solution:
    def subdomainVisits(self, cpdomains):
        counts = Counter()
        for row in cpdomains:
            num, domain = row.split()
            num = int(num)
            counts[domain] += num
            for i, ch in enumerate(domain):
                if ch == ".":
                    counts[domain[i + 1 :]] += num
        return [str(v) + " " + s for s, v in counts.items()]
