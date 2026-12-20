# LCP 48. 无限棋局

[力扣中国站原题](https://leetcode.cn/problems/fsa7oZ/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

无限五子棋棋盘上黑白黑依次落子，在双方都选择最优走法的前提下，判断三步内谁能获胜。

## 以五格窗口找立即获胜点和双重威胁

对四个直线方向枚举五格窗口，以窗口里第一枚棋子为锚点。四子一空给出下一步获胜点，三黑两空则把两个空位互相登记为后继获胜点。先判断黑方能否立刻赢，再看白方的立即获胜点有几个。

## 为什么成立

黑方无法立刻赢时，白方若已有两个不同获胜点便一定能赢。若仅有一个，黑方必须先堵住它。黑方第一步之后需要留下至少两个不同的获胜点，白方一次只能封住其中一个。新形成的获胜点必来自原先的三黑两空窗口。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def gobang(self, pieces):
        board = {(x, y): c for x, y, c in pieces}
        wins = [set(), set()]
        threats = defaultdict(set)
        for x, y, c in pieces:
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                # 以窗口中第一枚棋子为锚点，只枚举可能有至少三枚棋子的窗口。
                for left in range(3 if c == 0 else 2):
                    if left and (x - left * dx, y - left * dy) in board:
                        break
                    blanks = []
                    for k in range(-left, 5 - left):
                        p = (x + k * dx, y + k * dy)
                        color = board.get(p)
                        if color is None:
                            blanks.append(p)
                            if len(blanks) > 2 - c:
                                break
                        elif color != c:
                            break
                    else:
                        if len(blanks) == 1:
                            if c == 0:
                                return "Black"
                            wins[1].add(blanks[0])
                        elif len(blanks) == 2:
                            a, b = blanks
                            threats[a].add(b)
                            threats[b].add(a)
        if len(wins[1]) >= 2:
            return "White"
        choices = wins[1] or threats
        return "Black" if any(len(threats.get(p, ())) >= 2 for p in choices) else "None"
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

同一落点可能同时补齐多条线，判断威胁时必须按坐标去重。白方已有一个获胜点时，只能检查黑方落在该点能否形成双重威胁。

本地通过 2 组公开输入和 238 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 枚举 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
