# 752. 打开转盘锁

[力扣中国站原题](https://leetcode.cn/problems/open-the-lock/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/open-the-lock/submissions/764156674/)已核对 49/49 个用例。运行时间 39 ms，击败 **99.74%**，内存 19.3 MB，击败 98.95%。 [查看同语言对比](../../官方判题.md)

每次将一个十进制拨轮向前或向后转一格，求避开禁用状态并到达目标的最少步数。

## 从起点和目标双向逐层搜索

从起点与目标同时按层搜索，每轮选择当前边界较小的一侧扩展。邻居一旦位于另一侧的边界，就返回两侧合计步数。

## 为什么成立

每轮只向外推进一层，未相遇时两侧已覆盖的距离范围不交叠。首次发现连接两侧的边时得到的就是最短距离。

## Python 3 实现

```python
class Solution:
    def openLock(self, deadends, target):
        blocked = set(deadends)
        if "0000" in blocked or target in blocked:
            return -1
        if target == "0000":
            return 0
        a, b = {"0000"}, {target}
        used = blocked | a | b
        steps = 0
        while a and b:
            if len(a) > len(b):
                a, b = b, a
            nxt = set()
            steps += 1
            for s in a:
                for i, c in enumerate(s):
                    for delta in (-1, 1):
                        v = s[:i] + str((int(c) + delta) % 10) + s[i + 1 :]
                        if v in b:
                            return steps
                        if v not in used:
                            used.add(v)
                            nxt.add(v)
            a = nxt
        return -1
```

时间为 O(V+E)，辅助空间为 O(V)。

## 边界与验证

起点被禁用时立即返回负一。每个拨轮零与九相邻，总状态数 V 至多一万，边数 E 为常数倍。

本地通过 3 组公开输入和 25 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
