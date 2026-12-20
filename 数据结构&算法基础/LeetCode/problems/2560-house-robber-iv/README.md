# 2560. 打家劫舍 IV

[力扣中国站原题](https://leetcode.cn/problems/house-robber-iv/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从不相邻的房屋中选至少 k 间，让选中金额的最大值尽量小。

## 二分能力上限并尽早选房

二分允许选择的最大金额。扫描时只要当前金额符合上限且与上次所选不相邻，就选当前房屋。

## 为什么成立

将任何可行方案中的第一间房换成最早可选房屋，不会妨碍后面的房屋。递推可得贪心能选出最多房屋，且放宽上限只会让条件更容易满足。

## Python 3 实现

```python
class Solution:
    def minCapability(self, nums, k):
        lo, hi = min(nums), max(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            last = -2
            cnt = 0
            for i, x in enumerate(nums):
                if x <= mid and i > last + 1:
                    cnt += 1
                    last = i
                    if cnt == k:
                        break
            if cnt >= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n log(V+2))，V 为最大值与最小值之差，辅助空间为 O(1)。

## 边界与验证

达到 k 间就可停止本轮检查。首间房前用负二作为虚拟下标。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
