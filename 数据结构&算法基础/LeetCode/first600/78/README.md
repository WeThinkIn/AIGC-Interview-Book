# 78. 子集

中等 · 算法 · [原题](https://leetcode.cn/problems/subsets/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../77/README.md) · [下一题](../79/README.md)

给定互不重复的整数，列出全部子集，包含空集。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764029227/) | 10/10 | 1 ms | 12.30% | 19.2 MB | 52.67% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764032251/) | 10/10 | 0 ms | 100.00% | 19.2 MB | 52.67% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764170662/) | 10/10 | 0 ms | 100.00% | 9.6 MB | 94.89% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764170705/) | 10/10 | 1 ms | 47.71% | 43.7 MB | 22.34% |

</div>

## 每读一个元素就把已有子集扩充一份

初始只有空集。读到 x 时先固定现有结果数量，再为每个已有子集追加一份含 x 的新列表。旧子集原样保留。

### 为什么成立

任意子集按是否包含 x 可以唯一分为两类。原来的结果覆盖不含 x 的部分，追加操作一一覆盖含 x 的部分。所有结果总共存放 n·2ⁿ⁻¹ 个元素。

时间复杂度为 `O(n·2ⁿ)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

不能对正在不断增长的列表直接做无限制迭代。固定原长度可防止本轮新增的集合再次加入同一个 x。

### Python 3 · 基础解

```python
class Solution:
    def subsets(self, nums):
        result = [[]]
        for x in nums:
            size = len(result)
            for i in range(size):
                result.append(result[i] + [x])
        return result
```

## 按子集大小枚举组合

遍历要选取的元素个数，对每个大小使用组合迭代器，最后将元组转换成列表。

任一子集有唯一大小和唯一的递增下标序列，因此既无遗漏也无重复。

时间为 O(n·2ⁿ)，辅助空间为 O(n) 不含输出。零个元素的组合恰好产生一次空元组。总时间由所有子集的元素总数决定。

### Python 3 · 对照解

```python
from itertools import combinations


class Solution:
    def subsets(self, nums):
        return [
            list(p) for size in range(len(nums) + 1) for p in combinations(nums, size)
        ]
```

## C++ 与 Java 的实现细节

从空集开始，遇到新元素就复制已有子集并追加它。固定本轮开始时的长度，确保一个元素只出现一次。时间及结果空间均为 O(n·2ⁿ)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        vector<vector<int>> ans(1);
        ans.reserve(1 << nums.size());
        for (int x : nums) {
            int k = ans.size();
            for (int j = 0; j < k; ++j) {
                ans.push_back(ans[j]);
                ans.back().push_back(x);
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> ans = new ArrayList<>(1 << nums.length);
        ans.add(new ArrayList<>());
        for (int x : nums) {
            int k = ans.size();
            for (int i = 0; i < k; i++) {
                List<Integer> row = new ArrayList<>(ans.get(i));
                row.add(x);
                ans.add(row);
            }
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
