class Solution:
    def distributeCookies(self, cookies, k):
        cookies.sort(reverse=True)
        total = sum(cookies)
        lo = max(cookies[0], (total + k - 1) // k)
        loads = [0] * k
        for x in cookies:
            i = loads.index(min(loads))
            loads[i] += x
        best = max(loads)
        loads = [0] * k

        def search(i, peak):
            nonlocal best
            if best == lo:
                return
            if i == len(cookies):
                best = peak
                return
            seen = set()
            for j, old in enumerate(loads):
                if old in seen:
                    continue
                seen.add(old)
                nxt = old + cookies[i]
                if nxt < best:
                    loads[j] = nxt
                    search(i + 1, max(peak, nxt))
                    loads[j] = old

        search(0, 0)
        return best
