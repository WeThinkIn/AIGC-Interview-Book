# 1591. 奇怪的打印机 II

[力扣中国站原题](https://leetcode.cn/problems/strange-printer-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每种颜色只能打印一次实心矩形，可覆盖旧颜色，判断能否打印出指定图案。

## 按最小包围矩形建立颜色依赖图

每种颜色至少要覆盖其全部最终位置的最小包围框。框里若出现其他颜色，就要求它在当前颜色之后打印，最后检查依赖图能否拓扑排序。

## 为什么成立

任何可行顺序都必须满足这些覆盖依赖，存在环就无解。反过来，按拓扑序只打印最小包围框，每格所有非目标色都先于该格目标色，因此最终一定正确。

## Python 3 实现

```python
class Solution:
    def isPrintable(self, targetGrid):
        box = {}
        for i, row in enumerate(targetGrid):
            for j, c in enumerate(row):
                z = box.setdefault(c, [i, j, i, j])
                z[1] = min(j, z[1])
                z[2] = i
                z[3] = max(j, z[3])
        after = {}
        incoming = {c: 0 for c in box}
        for c, (x, y, u, v) in box.items():
            group = {
                targetGrid[i][j] for i in range(x, u + 1) for j in range(y, v + 1)
            } - {c}
            after[c] = group
            for z in group:
                incoming[z] += 1
        q = [x for x, k in incoming.items() if not k]
        for x in q:
            for y in after[x]:
                incoming[y] -= 1
                if not incoming[y]:
                    q.append(y)
        return len(q) == len(box)
```

时间为 O(Cmn) 期望，C 为颜色数，辅助空间为 O(C²)。

## 边界与验证

同一对颜色的依赖只记一次。包围框互相交叠并不直接表示无解，需要检查方向。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 数组 · 有向无环图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
