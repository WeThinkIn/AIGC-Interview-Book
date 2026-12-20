class Solution:
    def prisonAfterNDays(self, cells, n):
        state = tuple(cells)
        seen = {}
        while n:
            if state in seen:
                n %= seen[state] - n
                if not n:
                    break
            seen[state] = n
            state = (0,) + tuple(int(x == y) for x, y in zip(state, state[2:])) + (0,)
            n -= 1
        return list(state)
