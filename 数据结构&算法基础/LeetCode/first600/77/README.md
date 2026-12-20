# 77. 组合

中等 · 算法 · [原题](https://leetcode.cn/problems/combinations/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../76/README.md) · [下一题](../78/README.md)

从 1 到 n 中选择 k 个不同整数，所有选择不区分顺序。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/combinations/submissions/764035433/) | 27/27 | 37 ms | 99.04% | 60.3 MB | 34.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只枚举严格递增的下标序列

调用标准库 combinations 按下标递增顺序枚举长度为 k 的元组，逐个转成列表。底层以候选池和 k 个下标维护当前组合。

### 为什么成立

给每个无序组合排序，能得到唯一的严格递增序列。枚举这些序列恰好覆盖所有组合，转换每个结果需复制 k 项。

时间复杂度为 `O(k·C(n,k))`，辅助空间为 `O(n+k)，不含输出`。

### 边界条件

k 等于 n 时也有一个结果。若要求手写，可用递归维护下一个可选下界，并在剩余候选不足时停止。

### Python 3

```python
from itertools import combinations


class Solution:
    def combine(self, n: int, k: int) -> list[list[int]]:
        return [list(item) for item in combinations(range(1, n + 1), k)]
```

## C++ 与 Java 的实现细节

从最小组合开始，在右侧找仍可增大的最后一位，增加它并把后缀重置成最小连续序列。每个组合写出 k 个元素，时间 O(k·C(n,k))，辅助空间 O(k)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> combine(int n, int k) {
        vector<vector<int>> out;
        vector<int> a(k);
        iota(a.begin(), a.end(), 1);
        while (true) {
            out.push_back(a);
            int i = k - 1;
            while (i >= 0 && a[i] == n - k + 1 + i) --i;
            if (i < 0) break;
            ++a[i];
            for (int j = i + 1; j < k; j++) a[j] = a[j - 1] + 1;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> combine(int n, int k) {
        List<List<Integer>> out = new ArrayList<>();
        int[] a = new int[k];
        for (int i = 0; i < k; i++) a[i] = i + 1;
        while (true) {
            List<Integer> row = new ArrayList<>(k);
            for (int x : a) row.add(x);
            out.add(row);
            int i = k - 1;
            while (i >= 0 && a[i] == n - k + 1 + i) i--;
            if (i < 0)
                break;
            a[i]++;
            for (int j = i + 1; j < k; j++) a[j] = a[j - 1] + 1;
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 32 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
