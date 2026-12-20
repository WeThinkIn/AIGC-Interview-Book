# 1943. 描述绘画结果

[力扣中国站原题](https://leetcode.cn/problems/describe-the-painting/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

多条颜色互异的半开线段重叠混色，按最少的不重叠区间输出各段的颜色和。

## 在每个颜料端点切段并维护颜色和

每个起点记为加入颜色，每个终点记为移除颜色。依位置顺序扫描，用更新前的颜色和写出上一个端点到当前端点的有色部分。

## 为什么成立

相邻端点之间没有颜色进出，因此颜色集合恒定。每个端点都会改变至少一种独有颜色，即使颜色和不变，集合也已不同，仍需分段。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def splitPainting(self, segments):
        events = defaultdict(int)
        for a, b, c in segments:
            events[a] += c
            events[b] -= c
        ans = []
        prev = color = 0
        for x in sorted(events):
            if color:
                ans.append([prev, x, color])
            color += events[x]
            prev = x
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

无色空白不输出。起点与终点重合且变化量为零时也不能删除该事件。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
