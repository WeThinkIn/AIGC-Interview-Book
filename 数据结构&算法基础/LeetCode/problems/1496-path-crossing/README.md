# 1496. 判断路径是否相交

[力扣中国站原题](https://leetcode.cn/problems/path-crossing/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

按东南西北的单位步行走，判断轨迹是否与先前路径相交。

## 用格点集合判断路径是否重访

用实部与虚部分别记录两个坐标，起点和每个落点都记入集合。再次到达已有位置就返回真。

## 为什么成立

整点间的单位水平或竖直线段只能在端点与其他这种线段相遇，重合也会重复访问端点。因此检查格点是否重访已经充分。

## Python 3 实现

```python
class Solution:
    def isPathCrossing(self, path):
        pos = 0j
        moves = {"N": 1j, "S": -1j, "E": 1, "W": -1}
        seen = {pos}
        for d in path:
            pos += moves[d]
            if pos in seen:
                return True
            seen.add(pos)
        return False
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

回到起点也算相交。先检查再加入集合，避免把当前位置与自身比较。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
