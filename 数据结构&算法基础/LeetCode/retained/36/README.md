# 36. 有效的数独

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/36/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 让行、列和方块的约束分别占用不同的键

每个已填写的数字产生三条约束。若之前已有相同的约束，说明同一行、列或宫内有重复数字。只看 9×9 的固定棋盘时，时间、辅助空间均为 O(1)。若推广到边长 n，时间和辅助空间均为 O(n²)。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def isValidSudoku(self, board: list[list[str]]) -> bool:
        seen = set()
        for r, row in enumerate(board):
            for c, value in enumerate(row):
                if value == ".":
                    continue
                items = ((r, value), (value, c), (r // 3, c // 3, value))
                size = len(seen)
                seen.update(items)
                if len(seen) != size + 3:
                    return False
        return True
```
