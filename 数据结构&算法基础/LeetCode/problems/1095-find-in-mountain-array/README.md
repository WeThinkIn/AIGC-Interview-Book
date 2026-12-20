# 1095. 山脉数组中查找目标值

[力扣中国站原题](https://leetcode.cn/problems/find-in-mountain-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

只能通过给定接口读取山脉数组，找出目标值出现的最小下标，查询次数不能超过一百。

## 先找峰顶，再依次二分左右两段

比较相邻两个位置的值，利用坡向确定峰顶所在半区。峰顶确定后，先在左边的递增区间搜索，失败才在右边的递减区间继续找。

## 为什么成立

两侧都严格单调，单侧至多一个答案。先查包含峰顶的左区间能保证最小下标。长度至多一万，三轮二分合计不超过 56 次取值。

## Python 3 实现

```python
class Solution:
    def findInMountainArray(self, target, mountainArr):
        get = mountainArr.get
        n = mountainArr.length()
        l, r = 1, n - 2
        while l < r:
            mid = (l + r) // 2
            if get(mid) < get(mid + 1):
                l = mid + 1
            else:
                r = mid
        peak = l
        for l, r, increasing in ((0, peak, True), (peak + 1, n - 1, False)):
            while l <= r:
                mid = (l + r) // 2
                value = get(mid)
                if value == target:
                    return mid
                if (value < target) == increasing:
                    l = mid + 1
                else:
                    r = mid - 1
        return -1
```

时间为 O(log n) 次查询，辅助空间为 O(1)。

## 边界与验证

峰顶既不能是数组第一项，也不能是最后一项。下降区间中需要把比较后的移动方向反过来。

本地通过 2 组公开输入和 43 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 交互 · 三分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
