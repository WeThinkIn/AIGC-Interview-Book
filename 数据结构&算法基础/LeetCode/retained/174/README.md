# 174. 地下城游戏

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/174/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把每格原地改写成进入时的最低生命值

目标格先要求离开时至少剩 1 点生命。倒序处理其余格子，只比较有效的右侧和下方格子，取所需生命值较少的一条路。扣除当前房间增益后仍至少需要 1 点生命。时间 O(mn)，辅助空间 O(1)，会覆盖传入的地下城。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def calculateMinimumHP(self, dungeon):
        m, n = len(dungeon), len(dungeon[0])
        for i in range(m - 1, -1, -1):
            row = dungeon[i]
            for j in range(n - 1, -1, -1):
                if i == m - 1:
                    need = 1 if j == n - 1 else row[j + 1]
                elif j == n - 1:
                    need = dungeon[i + 1][j]
                else:
                    need = min(row[j + 1], dungeon[i + 1][j])
                need -= row[j]
                row[j] = need if need > 1 else 1
        return dungeon[0][0]
```
