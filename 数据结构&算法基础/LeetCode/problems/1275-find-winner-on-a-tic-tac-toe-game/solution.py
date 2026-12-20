class Solution:
    def tictactoe(self, moves):
        counts = [0] * 8
        for i, (x, y) in enumerate(moves):
            value = 1 if i % 2 == 0 else -1
            lines = [x, 3 + y]
            if x == y:
                lines.append(6)
            if x + y == 2:
                lines.append(7)
            for p in lines:
                counts[p] += value
                if abs(counts[p]) == 3:
                    return "A" if value == 1 else "B"
        return "Draw" if len(moves) == 9 else "Pending"
