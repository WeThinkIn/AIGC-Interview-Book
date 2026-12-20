# LCR 159. 库存管理 III

[力扣中国站原题](https://leetcode.cn/problems/zui-xiao-de-kge-shu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从库存列表中找出最小的 cnt 个余量，允许顺序任意。

## 按余量排序后截取所需前缀

若只需一项，直接取最小值。其余情况下用 Python 内置排序把所有余量按非降序排列，取出所需前缀。

## 为什么成立

排序后前 cnt 项不大于任何未选项，且重复余量仍按原出现次数保留。题设规模至多一万，内置排序的实际耗时可作为比较基线。

## Python 3 实现

```python
class Solution:
    def inventoryManagement(self, stock, cnt):
        if not cnt:
            return []
        if cnt == 1:
            return [min(stock)]
        stock.sort()
        return stock[:cnt]
```

时间为 O(n log n)，辅助空间为 O(n) 含排序临时空间。

## 边界与验证

排序会改动原数组。如果 cnt 很小且需流式处理，可改用只保存 cnt 项的大根堆。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 分治 · 快速选择 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
