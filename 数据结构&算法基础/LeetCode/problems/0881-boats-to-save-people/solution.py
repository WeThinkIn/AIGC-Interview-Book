class Solution:
    def numRescueBoats(self, people, limit):
        a = sorted(people)
        i, j = 0, len(a) - 1
        boats = 0
        while i <= j:
            if i < j and a[i] + a[j] <= limit:
                i += 1
            j -= 1
            boats += 1
        return boats
