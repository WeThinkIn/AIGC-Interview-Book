# 506. 相对名次

简单 · 算法 · [原题](https://leetcode.cn/problems/relative-ranks/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../505/README.md) · [下一题](../507/README.md)

按互不相同的分数评奖，按输入顺序返回每人的结果。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/relative-ranks/submissions/764052872/) | 18/18 | 4 ms | 85.94% | 19.8 MB | 95.98% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 排序下标后回填名次

按分数从高到低排列原下标，遍历排序结果时直接把奖牌或名次写回对应位置。

### 为什么成立

第 i 个下标所对应的分数之前恰好有 i 个更高分数，因此它的名次为 i+1。每个下标只写一次。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

人数不足三人时也只给实际存在的运动员颁奖。第四名起使用十进制字符串。

### Python 3

```python
class Solution:
    def findRelativeRanks(self, score):
        out = [""] * len(score)
        medals = ("Gold Medal", "Silver Medal", "Bronze Medal")
        for rank, i in enumerate(
            sorted(range(len(score)), key=score.__getitem__, reverse=True)
        ):
            out[i] = medals[rank] if rank < 3 else str(rank + 1)
        return out
```

## C++ 与 Java 的实现细节

按分数从高到低排列原下标。前三个位置写入奖牌名，其余写入十进制名次，最后按原顺序返回。时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> findRelativeRanks(vector<int>& score) {
        int n = score.size();
        vector<int> idx(n);
        iota(idx.begin(), idx.end(), 0);
        sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
        vector<string> out(n);
        string medal[] = {"Gold Medal", "Silver Medal", "Bronze Medal"};
        for (int i = 0; i < n; i++)
            out[idx[i]] = i < 3 ? medal[i] : to_string(i + 1);
        return out;
    }
};
```

### Java

```java
class Solution {
    public String[] findRelativeRanks(int[] score) {
        int n = score.length;
        Integer[] idx = new Integer[n];
        for (int i = 0; i < n; i++)
            idx[i] = i;
        Arrays.sort(idx, (a, b) -> Integer.compare(score[b], score[a]));
        String[] medal = {"Gold Medal", "Silver Medal", "Bronze Medal"}, out = new String[n];
        for (int i = 0; i < n; i++)
            out[idx[i]] = i < 3 ? medal[i] : Integer.toString(i + 1);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
