# 2273. 移除字母异位词后的结果数组

[力扣中国站原题](https://leetcode.cn/problems/find-resultant-array-after-removing-anagrams/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

相邻两个单词若互为字母异位词就删除后一个，求不能继续删除时的剩余数组。

## 用排序后的字母序列识别相邻异位词

为每个词计算按字母排序的签名，与上一个保留词的签名相同就跳过，否则保留并更新签名。

## 为什么成立

互为异位词等价于排序结果相同。连续同签名段的首词不会被该段内部操作删除，之后各词都可删掉。不同段的首词仍互不相同，因此不会引发跨段合并。

## Python 3 实现

```python
class Solution:
    def removeAnagrams(self, words):
        prev = None
        ans = []
        for w in words:
            key = sorted(w)
            if key != prev:
                ans.append(w)
                prev = key
        return ans
```

时间为 O(Σ Lᵢ log(Lᵢ+1))，辅助空间为 O(L)，L 为最长词长度，不计输出。

## 边界与验证

保留的是原始单词的写法，重复出现但被其他类隔开的单词不能删除。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
