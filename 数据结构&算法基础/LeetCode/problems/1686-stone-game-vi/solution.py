class Solution:
    def stoneGameVI(self, aliceValues, bobValues):
        order = sorted(
            range(len(aliceValues)),
            key=lambda i: aliceValues[i] + bobValues[i],
            reverse=True,
        )
        diff = sum(
            aliceValues[i] if j % 2 == 0 else -bobValues[i] for j, i in enumerate(order)
        )
        return (diff > 0) - (diff < 0)
