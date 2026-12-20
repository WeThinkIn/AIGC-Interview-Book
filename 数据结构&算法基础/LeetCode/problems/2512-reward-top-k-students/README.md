# 2512. 奖励最顶尖的 K 名学生

[力扣中国站原题](https://leetcode.cn/problems/reward-top-k-students/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

正面词加三分，负面词减一分，按总分从高到低、同分学号从小到大返回前 k 名学生。

## 按负得分和学号选取前 k 名

将正负词预先映射为各自权重，按空格分词求和。把负总分和学号作为二元键，用小值选择函数取排名最靠前的 k 项。

## 为什么成立

相同词每次出现都独立贡献，权重相加精确得到评语分数。取负后高分在前，学号只在分数相等时参与比较，因此最小的 k 个键恰好对应入选者。

## Python 3 实现

```python
from heapq import nsmallest


class Solution:
    def topStudents(self, positive_feedback, negative_feedback, report, student_id, k):
        weight = dict.fromkeys(positive_feedback, 3)
        weight.update(dict.fromkeys(negative_feedback, -1))

        def key(i):
            return (-sum(weight.get(w, 0) for w in report[i].split()), student_id[i])

        return [student_id[i] for i in nsmallest(k, range(len(report)), key=key)]
```

时间为 O(L + n log(k+1))，L 为文本及词库总长度，辅助空间为 O(d + k + M)，d 为词库大小，M 为最长评语长度。

## 边界与验证

不属于任何词表的单词按零分处理。学生可能得负分，不能把分数截到零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
