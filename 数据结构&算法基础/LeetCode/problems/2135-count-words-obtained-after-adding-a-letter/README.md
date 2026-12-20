# 2135. 统计追加字母可以获得的单词数

[力扣中国站原题](https://leetcode.cn/problems/count-words-obtained-after-adding-a-letter/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

给起始词添加一个未出现过的字母再重排，统计能得到的目标词个数。

## 从目标字母集合删去一位反查

把每个起始词转成二十六位掩码放入集合，逐一清除目标词中的某个置位并查询。

## 为什么成立

每个词内部无重复字母，重排后可用字母集合唯一描述。能从目标词删除一个字母得到起始集合，恰好说明可以通过一次追加和重排得到它。

## Python 3 实现

```python
class Solution:
    def wordCount(self, startWords, targetWords):
        def mask(w):
            value = 0
            for ch in w:
                value |= 1 << (ord(ch) - 97)
            return value

        starts = {mask(w) for w in startWords}
        ans = 0
        for w in targetWords:
            value = mask(w)
            bits = value
            while bits:
                bit = bits & -bits
                if value ^ bit in starts:
                    ans += 1
                    break
                bits -= bit
        return ans
```

时间为 O(L)，L 为所有单词总长度，辅助空间为 O(s)，s 为起始单词数。

## 边界与验证

一个目标词有多种来源时只计一次，列表中重复列出的目标词则独立计数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
