# 90. 子集 II

中等 · 算法 · [原题](https://leetcode.cn/problems/subsets-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../89/README.md) · [下一题](../91/README.md)

枚举可能含重复元素的数组的全部不同子集。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/subsets-ii/submissions/764035978/) | 21/21 | 0 ms | 100.00% | 19 MB | 99.64% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 重复值只扩展上一轮新增的子集

排序后顺序处理各项。第一次遇到某个值时扩展所有已有子集。该值连续出现时，只向上一轮新生成的子集追加一份。

### 为什么成立

同一个值第 r 次出现时，上一轮新增的子集恰好含有 r−1 份该值。只对它们追加就只产生 r 份的情况，其他份数已经全部存在。Z 为不同子集数量。

时间复杂度为 `O(n log n + n·Z) 上界`，辅助空间为 `O(n) 排序工作区，不含输出`。

### 边界条件

保存旧列表长度后再追加，避免当前轮生成的结果被本轮再次使用。初始空集必须保留。

### Python 3

```python
class Solution:
    def subsetsWithDup(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        answer = [[]]
        start = 0
        for i, value in enumerate(nums):
            old_size = len(answer)
            first = start if i and nums[i - 1] == value else 0
            for j in range(first, old_size):
                answer.append(answer[j] + [value])
            start = old_size
        return answer
```

## C++ 与 Java 的实现细节

排序后遇到相同值，只扩展上一轮新加入的子集，确保在同一基础上每个重复次数只生成一次。最坏时间及结果空间 O(n·2ⁿ)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> subsetsWithDup(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> out(1);
        int start = 0;
        for (int i = 0; i < nums.size(); i++) {
            int n = out.size();
            for (int j = i && nums[i] == nums[i - 1] ? start : 0; j < n; j++) {
                auto row = out[j];
                row.push_back(nums[i]);
                out.push_back(move(row));
            }
            start = n;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> subsetsWithDup(int[] nums) {
        Arrays.sort(nums);
        List<List<Integer>> out = new ArrayList<>();
        out.add(new ArrayList<>());
        int start = 0;
        for (int i = 0; i < nums.length; i++) {
            int n = out.size();
            for (int j = i > 0 && nums[i] == nums[i - 1] ? start : 0; j < n; j++) {
                List<Integer> row = new ArrayList<>(out.get(j));
                row.add(nums[i]);
                out.add(row);
            }
            start = n;
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 32 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
