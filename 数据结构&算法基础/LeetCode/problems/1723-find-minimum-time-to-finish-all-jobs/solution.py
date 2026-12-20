class Solution:
    def minimumTimeRequired(self, jobs, k):
        jobs = sorted(jobs, reverse=True)
        load = [0] * k
        total = sum(jobs)
        floor = max(jobs[0], (total + k - 1) // k)
        for job in jobs:
            load[load.index(min(load))] += job
        best = max(load)
        load = [0] * k

        def assign(i, peak):
            nonlocal best
            if peak >= best or best == floor:
                return
            if i == len(jobs):
                best = peak
                return
            x = jobs[i]
            seen = set()
            for j, v in enumerate(load):
                if v in seen or v + x >= best:
                    continue
                seen.add(v)
                load[j] += x
                assign(i + 1, max(peak, v + x))
                load[j] = v
                if not v or best == floor:
                    break

        assign(0, 0)
        return best
