# 217. 存在重复元素

[力扣中国站原题](https://leetcode.cn/problems/contains-duplicate/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/contains-duplicate/submissions/764042456/)已核对 80/80 个用例。运行时间 10 ms，击败 **93.85%**，内存 32.5 MB，击败 41.95%。 [查看同语言对比](../../官方判题.md)

判断数组内是否有至少出现两次的值。

## 用集合大小判断是否重复

将数组转换为集合，比较去重前后的元素数量。

## 为什么成立

每个不同值在集合里恰保留一份。数量减少等价于至少一个值的出现次数大于一。

## Python 3 实现

```python
class Solution:
    def containsDuplicate(self, nums):
        return len(set(nums)) != len(nums)
```

时间为 平均 O(n)，辅助空间为 O(n)。

## 边界与验证

负数和零与其他整数处理方式相同。若输入可改写且内存有限，也可先排序再检查相邻值。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
