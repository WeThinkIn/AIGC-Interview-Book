from functools import cache


class Solution:
    def shoppingOffers(self, price, special, needs):
        bundles = []
        for offer in special:
            q = offer[:-1]
            if (
                all(x <= y for x, y in zip(q, needs))
                and sum(x * p for x, p in zip(q, price)) > offer[-1]
            ):
                bundles.append((q, offer[-1]))

        @cache
        def cost(rem):
            ans = sum(x * p for x, p in zip(rem, price))
            for q, fee in bundles:
                if all(x <= y for x, y in zip(q, rem)):
                    nxt = tuple(y - x for x, y in zip(q, rem))
                    ans = min(ans, fee + cost(nxt))
            return ans

        return cost(tuple(needs))
