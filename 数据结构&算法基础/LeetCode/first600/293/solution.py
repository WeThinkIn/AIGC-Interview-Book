class Solution:
    def generatePossibleNextMoves(self, currentState):
        return [
            currentState[:i] + "--" + currentState[i + 2 :]
            for i in range(len(currentState) - 1)
            if currentState.startswith("++", i)
        ]
