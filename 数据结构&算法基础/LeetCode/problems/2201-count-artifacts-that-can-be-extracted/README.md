# 2201. 统计可以提取的工件

[力扣中国站原题](https://leetcode.cn/problems/count-artifacts-that-can-be-extracted/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每件工件占据矩形内的若干格，只有这些格子都挖开才可以取出，统计能取出的工件。

## 用已挖格子的集合检查每件工件

把已挖位置存进集合，逐件枚举矩形内的所有坐标，检查是否都在集合中。

## 为什么成立

能取出当且仅当工件的格子集合包含于已挖集合。每件至多占四格，遍历小矩形可以在常数次查询后确定结果。

## Python 3 实现

```python
class Solution:
    def digArtifacts(self, n, artifacts, dig):
        dug = {(r, c) for r, c in dig}
        return sum(
            all(
                (r, c) in dug
                for r in range(top, bottom + 1)
                for c in range(left, right + 1)
            )
            for top, left, bottom, right in artifacts
        )
```

时间为 O(d + a)，d 为挖掘次数，a 为工件数，辅助空间为 O(d)。

## 边界与验证

右下端点也属于工件。未覆盖工件的位置即使已被挖开，也不会影响计数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
