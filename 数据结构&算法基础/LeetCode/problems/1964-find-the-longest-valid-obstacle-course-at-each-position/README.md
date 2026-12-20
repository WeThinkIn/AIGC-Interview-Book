# 1964. 找出到每个位置为止最长的有效障碍赛跑路线

[力扣中国站原题](https://leetcode.cn/problems/find-the-longest-valid-obstacle-course-at-each-position/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

对每个位置求必须以它结尾的最长非递减子序列长度。

## 按非递减子序列的最小末项定位当前长度

按长度维护当前能实现的最小末项，用右二分找到第一项严格大于当前高度的位置。把当前高度接在前一长度后，并替换或追加该末项。

## 为什么成立

能接上当前高度的最长记录正好是最后一个末项不超过它的长度。新的末项不会使未来的可选范围变差，二分得到的长度加一就是以当前项结尾的最大值。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def longestObstacleCourseAtEachPosition(self, obstacles):
        tails = []
        ans = []
        for x in obstacles:
            i = bisect_right(tails, x)
            if i == len(tails):
                tails.append(x)
            else:
                tails[i] = x
            ans.append(i + 1)
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相等高度允许连续选择，必须用右二分。输出的是本位置形成的长度，不一定等于整个前缀的历史最长值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 数组 · 二分查找 · 最长上升子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
