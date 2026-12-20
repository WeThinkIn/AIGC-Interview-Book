# LCP 49. 环形闯关游戏

[力扣中国站原题](https://leetcode.cn/problems/K8GULz/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

环上的每个关卡需要最低积分，挑战后将积分与关卡值按位或。可以任选起点，求能走完全部关卡的最小初始积分。

## 按位试删初始积分，合并已经探索过的区间

在一个最大值处断开环，积分达到该值便可通关。对给定初始值，从左往右尝试起点，尽量向右扩展，遇阻后向左吞并。保存失败区间的左右边界和最终积分。若后来从右侧越过它的阻挡点，就能整段合并。

## 为什么成立

一次探索停下时，已覆盖区间内的任何起点都不可能越过它的两端。后来若从右侧跨回，其积分已不小于先前右侧阻挡点，严格超过旧区间的最终积分，整段都可收下。每个位置只需首次扫描和常数次合并。初始值增加二进制置位能保持可行性，从最高位起尝试清零即可得到最小值。U 为最大关卡值。

## Python 3 实现

```python
class Solution:
    def ringGame(self, challenge):
        largest = max(challenge)
        p = challenge.index(largest)
        # 一旦能够挑战最大值，后续就可沿环走完。
        line = challenge[p + 1 :] + challenge[:p]
        n = len(line)

        def possible(initial):
            if initial >= largest:
                return True
            completed = {}
            i = 0
            while i < n:
                if line[i] > initial:
                    i += 1
                    continue
                l = r = i
                score = initial
                while True:
                    while r < n and line[r] <= score:
                        score |= line[r]
                        r += 1
                    if score >= largest:
                        return True
                    if l == 0 or line[l - 1] > score:
                        break
                    if l in completed:
                        l, old = completed[l]
                        score |= old
                    else:
                        l -= 1
                        score |= line[l]
                completed[r] = l, score
                i = r + 1
            return False

        answer = (1 << largest.bit_length()) - 1
        for bit in range(largest.bit_length() - 1, -1, -1):
            trial = answer ^ (1 << bit)
            if possible(trial):
                answer = trial
        return answer
```

时间为 O(n log U)，辅助空间为 O(n)。

## 边界与验证

按数值增大未必保留原来拥有的二进制位，不能直接按数值二分。只有按位包含关系才能保证可行性单调。

本地通过 3 组公开输入和 746 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 并查集 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
