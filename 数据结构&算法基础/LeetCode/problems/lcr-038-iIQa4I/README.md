# LCR 038. 每日温度

[力扣中国站原题](https://leetcode.cn/problems/iIQa4I/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

对每天计算还要等几天才首次遇到严格更暖的一天，没有则填零。

## 用单调栈等待第一次更高的温度

栈中保存尚未得到答案的日期下标，温度从底到顶非递增。新温度高于栈顶时逐个弹出，答案为当前下标减去旧下标。

## 为什么成立

某天下标能留在栈中，说明此前没有遇到严格更暖的一天。第一次被弹出时当前温度恰好满足条件，因此得到的距离最小。每个下标至多进出栈各一次。

## Python 3 实现

```python
class Solution:
    def dailyTemperatures(self, temperatures):
        result = [0] * len(temperatures)
        waiting = []
        for i, t in enumerate(temperatures):
            while waiting and temperatures[waiting[-1]] < t:
                prev = waiting.pop()
                result[prev] = i - prev
            waiting.append(i)
        return result
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相同温度不算升温。输入 [30,30,31] 应输出 [2,1,0]，不能在第二天把第一天弹出。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
