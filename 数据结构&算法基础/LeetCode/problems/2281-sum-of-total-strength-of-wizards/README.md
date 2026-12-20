# 2281. 巫师的总力量和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-total-strength-of-wizards/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每个非空子数组的力量为最小值乘以元素和，求所有子数组力量之和并取模。

## 单调栈划分最小值归属，二重前缀和计算区间总和

用递增栈找到每个位置左边严格较小、右边不大于它的边界。将子数组和写成两个前缀值之差，再用前缀和的前缀和，分别汇总所有可取右端点和左端点。

## 为什么成立

每段只归给最右侧最小值。位置 i 弹出时，左端点从左边界后一位到 i，右端点从 i 到右边界前一位。每个右前缀被左端选择数次，每个左前缀被右端选择数次，二者相减就是这组子数组的和。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def totalStrength(self, strength):
        n = len(strength)
        mod = 1000000007
        p = list(accumulate(accumulate(strength, initial=0), initial=0))
        stack = [-1]
        ans = 0
        for right in range(n + 1):
            while len(stack) > 1 and (
                right == n or strength[stack[-1]] >= strength[right]
            ):
                mid = stack.pop()
                left = stack[-1]
                tail = (p[right + 1] - p[mid + 1]) * (mid - left)
                head = (p[mid + 1] - p[left + 1]) * (right - mid)
                ans = (ans + strength[mid] * (tail - head)) % mod
            stack.append(right)
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等值在右侧弹出，避免重复归属。两层前缀数组都以零开头，末尾再统一清栈。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 前缀和 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
