class Solution:
    def convert(self, s: str, numRows: int) -> str:
        if numRows < 2 or numRows >= len(s):
            return s
        step = 2 * (numRows - 1)
        answer = []
        for row in range(numRows):
            if row == 0 or row == numRows - 1:
                answer.append(s[row::step])
            else:
                diagonal = step - 2 * row
                for i in range(row, len(s), step):
                    answer.append(s[i])
                    if i + diagonal < len(s):
                        answer.append(s[i + diagonal])
        return "".join(answer)
