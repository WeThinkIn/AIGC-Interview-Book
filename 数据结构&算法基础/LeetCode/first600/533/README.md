# 533. 孤独像素 II

中等 · 算法 · [原题](https://leetcode.cn/problems/lonely-pixel-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../532/README.md) · [下一题](../534/README.md)

统计行列黑点数都为指定值且同列黑点所在行完全相同的像素。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0533.Lonely%20Pixel%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 行模式计数与列频率

对恰有 target 个黑点的行统计完整行模式出现次数。同时为所有行累计列计数。只在出现 target 次的模式中筛选同样满足列计数的黑点位置。

### 为什么成立

目标列中若已有 target 个同模式黑点且总数也为 target，就不可能再有其他模式。反过来合法列必然满足这两个计数条件。

时间复杂度为 `O(mn) 期望`，辅助空间为 `O(mn)`。

### 边界条件

黑点数不合格的行仍可能破坏列条件。每条合格列包含 target 个需要计入的像素。

### Python 3

```python
from collections import Counter


class Solution:
    def findBlackPixel(self, picture, target):
        freq = Counter()
        cols = [0] * len(picture[0])
        for row in picture:
            if row.count("B") == target:
                freq["".join(row)] += 1
            for j, c in enumerate(row):
                if c == "B":
                    cols[j] += 1
        return target * sum(
            count == target and c == "B" and cols[j] == target
            for row, count in freq.items()
            for j, c in enumerate(row)
        )
```

## C++ 与 Java 的实现细节

只给黑点数等于目标的行建立频次表。某行模式恰好出现 target 次，且对应黑点所在列也恰好有 target 个黑点时，该列的所有黑点都满足条件。期望时间 O(mn)，保存行模式最坏 O(mn) 空间。

### C++

```cpp
class Solution {
public:
    int findBlackPixel(vector<vector<char>>& picture, int target) {
        int n = picture[0].size(), ans = 0;
        vector<int> col(n);
        unordered_map<string, int> freq;
        for (auto& row : picture) {
            int count = 0;
            for (int j = 0; j < n; j++)
                if (row[j] == 'B') {
                    count++;
                    col[j]++;
                }
            if (count == target) freq[string(row.begin(), row.end())]++;
        }
        for (auto& [s, c] : freq)
            if (c == target)
                for (int j = 0; j < n; j++)
                    if (col[j] == target && s[j] == 'B') ans += target;
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findBlackPixel(char[][] picture, int target) {
        int n = picture[0].length, ans = 0;
        int[] col = new int[n];
        Map<String, Integer> freq = new HashMap<>();
        for (char[] row : picture) {
            int count = 0;
            for (int j = 0; j < n; j++)
                if (row[j] == 'B') {
                    count++;
                    col[j]++;
                }
            if (count == target) freq.merge(new String(row), 1, Integer::sum);
        }
        for (var e : freq.entrySet())
            if (e.getValue() == target)
                for (int j = 0; j < n; j++)
                    if (col[j] == target && e.getKey().charAt(j) == 'B') ans += target;
        return ans;
    }
}
```

## 本地复核

Python 3 通过 293 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
