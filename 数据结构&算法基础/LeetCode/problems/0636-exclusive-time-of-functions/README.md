# 636. 函数的独占时间

[力扣中国站原题](https://leetcode.cn/problems/exclusive-time-of-functions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/exclusive-time-of-functions/submissions/764150324/)已核对 121/121 个用例。运行时间 6 ms，击败 **80.13%**，内存 19.1 MB，击败 80.35%。 [查看同语言对比](../../官方判题.md)

从单线程嵌套调用日志统计每个函数独自占用的时间。

## 把结束时间转成右开区间

以栈顶表示当前运行的函数，维护还没计费的起点。开始事件把此前区间记给原栈顶，结束事件要把当时那一整个单位也算入。

## 为什么成立

相邻事件之间没有切换，独占时间全部属于当时的栈顶。把结束时间右移一格后，结算区间首尾相接，每个执行单位恰好被计入一次。

## Python 3 实现

```python
class Solution:
    def exclusiveTime(self, n, logs):
        times = [0] * n
        stack = []
        cursor = 0
        for line in logs:
            name, op, stamp = line.split(":")
            t = int(stamp)
            if op == "start":
                if stack:
                    times[stack[-1]] += t - cursor
                stack.append(int(name))
                cursor = t
            else:
                times[stack.pop()] += t + 1 - cursor
                cursor = t + 1
        return times
```

时间为 O(L+n)，L 为日志总长度，辅助空间为 O(h)，h 为调用深度，不计输出。

## 边界与验证

同一函数可以递归调用。栈保存每次调用，结果按函数编号汇总。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
