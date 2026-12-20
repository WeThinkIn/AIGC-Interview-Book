# 1299. 将每个元素替换为右侧最大元素

[力扣中国站原题](https://leetcode.cn/problems/replace-elements-with-greatest-element-on-right-side/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

把数组的每个位置替换为原数组右侧的最大值，最后一项设为负一。

## 从右向左维护严格后缀最大值

倒序遍历。先保存当前位置原值，再写入已经处理过的右侧最大值，最后用原值更新该最大值。

## 为什么成立

处理位置 i 之前，累计值只包含原来下标大于 i 的元素。写入后再纳入当前原值，恰好建立处理下一个位置所需的状态。

## Python 3 实现

```python
class Solution:
    def replaceElements(self, arr):
        best = -1
        for i in range(len(arr) - 1, -1, -1):
            x = arr[i]
            arr[i] = best
            if x > best:
                best = x
        return arr
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

输入值全部为正，负一可以同时表示空后缀和最后一个位置的指定返回值。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
