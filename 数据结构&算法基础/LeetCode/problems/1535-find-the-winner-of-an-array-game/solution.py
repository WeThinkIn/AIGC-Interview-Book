class Solution:
    def getWinner(self, arr, k):
        champ = arr[0]
        wins = 0
        for i in range(1, len(arr)):
            if arr[i] > champ:
                champ = arr[i]
                wins = 0
            wins += 1
            if wins >= k:
                return champ
        return champ
