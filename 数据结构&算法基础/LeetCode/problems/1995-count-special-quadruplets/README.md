# 1995. 统计特殊四元组

[力扣中国站原题](https://leetcode.cn/problems/count-special-quadruplets/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计满足 a<b<c<d 且前三项之和等于第四项的下标四元组。

## 在第三个下标之前逐步加入所有两数和

从左到右选定第三个下标 c。把第二下标为 c−1 的所有数对和加入频次表，再依次考察 c 后的第四项，查找它与第三项之差的出现次数。

## 为什么成立

处理 c 时表里恰好有所有第二下标小于 c 的数对。合法等式改写为前两数之和等于末两数之差，故每条查到的记录都对应一个合法四元组，各组只在自己的第三下标处统计。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def countQuadruplets(self, nums):
        freq = defaultdict(int)
        ans = 0
        for j in range(1, len(nums) - 2):
            for i in range(j):
                freq[nums[i] + nums[j]] += 1
            for l in range(j + 2, len(nums)):
                ans += freq[nums[l] - nums[j + 1]]
        return ans
```

时间为 O(n²) 期望，辅助空间为 O(n²) 上界，题设值域内为常数。

## 边界与验证

相同和的下标对按重数统计。第三个下标右边必须至少再有一项。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
