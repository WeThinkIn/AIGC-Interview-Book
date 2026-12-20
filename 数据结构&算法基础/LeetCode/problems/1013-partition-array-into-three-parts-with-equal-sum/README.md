# 1013. 将数组分成和相等的三个部分

[力扣中国站原题](https://leetcode.cn/problems/partition-array-into-three-parts-with-equal-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

把数组分为三个连续非空部分，使三段的元素和相等。

## 依次寻找两个最早完成的等和段

总和必须能被三整除。预留最后一个位置，在其余部分依次寻找和为三分之一总和的两段。

## 为什么成立

若存在合法的两个分界，最早完成第一段不会晚于原第一分界。提前截出的差额和为零，不影响第二段在原第二分界完成。前两段均满足时第三段自动满足。

## Python 3 实现

```python
class Solution:
    def canThreePartsEqualSum(self, arr):
        total = sum(arr)
        if total % 3:
            return False
        goal = total // 3
        parts = acc = 0
        for i in range(len(arr) - 1):
            acc += arr[i]
            if acc == goal:
                parts += 1
                if parts == 2:
                    return True
                acc = 0
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

总和为零时也要真正读到两个非空片段。负数允许出现，不能按前缀和大小提前退出。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
