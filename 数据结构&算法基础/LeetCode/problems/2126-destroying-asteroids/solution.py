class Solution:
    def asteroidsDestroyed(self, mass, asteroids):
        minima = [float("inf")] * 18
        sums = [0] * 18
        for x in asteroids:
            b = x.bit_length()
            sums[b] += x
            if x < minima[b]:
                minima[b] = x
        for lo, total in zip(minima, sums):
            if total:
                if mass < lo:
                    return False
                mass += total
        return True
