class Solution:
    def matchPlayersAndTrainers(self, players, trainers):
        players.sort()
        trainers.sort()
        i = 0
        for cap in trainers:
            if cap >= players[i]:
                i += 1
                if i == len(players):
                    break
        return i
