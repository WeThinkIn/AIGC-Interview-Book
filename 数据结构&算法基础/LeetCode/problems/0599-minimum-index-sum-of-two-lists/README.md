# 599. 两个列表的最小索引总和

[力扣中国站原题](https://leetcode.cn/problems/minimum-index-sum-of-two-lists/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/minimum-index-sum-of-two-lists/submissions/764149152/)已核对 137/137 个用例。运行时间 4 ms，击败 **90.46%**，内存 19.4 MB，击败 84.65%。 [查看同语言对比](../../官方判题.md)

找出两份列表中下标之和最小的全部公共字符串。

## 短表建索引，长表按下标剪枝

记录较短列表中每个字符串的位置，依次检查另一份列表。更小的下标和会重置答案，并列则追加。

## 为什么成立

每个公共项在两表中都唯一，对应唯一的下标和。另一表的当前位置已经大于最优和时，后续即使匹配到下标零也无法追平。

## Python 3 实现

```python
class Solution:
    def findRestaurant(self, list1, list2):
        if len(list1) > len(list2):
            list1, list2 = list2, list1
        index = {s: i for i, s in enumerate(list1)}
        best = len(list1) + len(list2)
        ans = []
        for j, value in enumerate(list2):
            if j > best:
                break
            i = index.get(value)
            if i is None:
                continue
            if i + j < best:
                best, ans = i + j, [value]
            elif i + j == best:
                ans.append(value)
        return ans
```

时间为 O(m+n) 期望，按题设字符串长度有界，辅助空间为 O(min(m,n))。

## 边界与验证

剪枝必须使用严格大于。下标零是有效匹配，用 None 判断缺失。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
