# 575. 分糖果

简单 · 算法 · [原题](https://leetcode.cn/problems/distribute-candies/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../574/README.md) · [下一题](../576/README.md)

从偶数颗糖中选一半，求最多有多少种口味。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/distribute-candies/submissions/764148368/) | 206/206 | 26 ms | 45.35% | 20.9 MB | 58.14% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 同时考虑可选数量与种类上限

计算不同种类总数，与允许选择的颗数取较小值。

### 为什么成立

每种先取一颗就能达到两个上限中的较小者。若种类不足，再从已有种类补足颗数，种类总数不会减少。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(d)，d 为糖果种类数`。

### 边界条件

重复次数不影响能否取到该种类的第一颗糖。

### Python 3

```python
class Solution:
    def distributeCandies(self, candyType):
        return min(len(candyType) // 2, len(set(candyType)))
```

## C++ 与 Java 的实现细节

能吃到的种类数同时受总种类和糖果配额限制。只要已见种类数达到配额就可以提前结束，否则扫描到最后。期望时间 O(n)，空间 O(不同种类数)。

### C++

```cpp
class Solution {
public:
    int distributeCandies(vector<int>& candyType) {
        unordered_set<int> seen;
        int limit = candyType.size() / 2;
        for (int x : candyType) {
            seen.insert(x);
            if (seen.size() == limit) return limit;
        }
        return seen.size();
    }
};
```

### Java

```java
class Solution {
    public int distributeCandies(int[] candyType) {
        Set<Integer> seen = new HashSet<>();
        int limit = candyType.length / 2;
        for (int x : candyType) {
            seen.add(x);
            if (seen.size() == limit) return limit;
        }
        return seen.size();
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
