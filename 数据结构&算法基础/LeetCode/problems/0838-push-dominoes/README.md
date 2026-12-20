# 838. 推多米诺

[力扣中国站原题](https://leetcode.cn/problems/push-dominoes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

根据初始倒向，求多米诺骨牌停止变化时的状态。

## 按左右受力边界分段求终态

在两端虚设向外的力，用相邻非直立骨牌划分区间。同向就整段跟随，相向则从两边向中间填入，背向时保持原样。

## 为什么成立

相邻受力点之间的骨牌只可能先受到两端之一的作用。相向情况下离哪端近就先向相应方向倒，等距位置同时受力而保持直立。

## Python 3 实现

```python
class Solution:
    def pushDominoes(self, dominoes):
        out = list(dominoes)
        last = -1
        direction = "L"
        for i, c in enumerate(dominoes + "R"):
            if c == ".":
                continue
            if c == direction:
                for j in range(last + 1, i):
                    out[j] = c
            elif direction == "R":
                a, b = last + 1, i - 1
                while a < b:
                    out[a], out[b] = "R", "L"
                    a += 1
                    b -= 1
            direction, last = c, i
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

虚设的左右边界只负责统一处理首尾，不能输出到结果中。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
