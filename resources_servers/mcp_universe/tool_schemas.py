# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI function-tool schemas for the MCP-Universe financial_analysis MCP servers.

Descriptions are the upstream tool descriptions from SalesforceAIResearch/MCP-Universe @
0df6c42717f2a618d34f5b271efd05be462b9e4d (mcpuniverse/mcp/servers/yahoo_finance/server.py) and
mcp-server-calculator. Parameter schemas mirror the tools' signatures and enum values.
"""

from __future__ import annotations

from typing import Any


YFINANCE_TOOLS = {'get_historical_stock_prices': {'type': 'function',
                                 'name': 'get_historical_stock_prices',
                                 'description': 'Get historical stock prices for a given ticker symbol from yahoo '
                                                'finance. Include the following information: Date, Open, High, Low, '
                                                'Close, Volume, Adj Close.\n'
                                                '    Args:\n'
                                                '        ticker: str\n'
                                                '            The ticker symbol of the stock to get historical prices '
                                                'for, e.g. "AAPL"\n'
                                                '        start_date: str\n'
                                                '            format: yyyy-mm-dd\n'
                                                '        end_date: str\n'
                                                '            format: yyyy-mm-dd\n'
                                                '        interval: str\n'
                                                '            Valid intervals: '
                                                '1m,2m,5m,15m,30m,60m,90m,1h,1d,5d,1wk,1mo,3mo\n'
                                                '            Intraday data cannot extend last 60 days\n'
                                                '            Default is "1d"',
                                 'parameters': {'type': 'object',
                                                'properties': {'ticker': {'type': 'string',
                                                                          'description': 'The ticker symbol of the '
                                                                                         'stock, e.g. "AAPL"'},
                                                               'start_date': {'type': 'string',
                                                                              'description': 'Start date, format '
                                                                                             'yyyy-mm-dd'},
                                                               'end_date': {'type': 'string',
                                                                            'description': 'End date, format '
                                                                                           'yyyy-mm-dd'},
                                                               'interval': {'type': 'string',
                                                                            'description': 'Valid intervals: '
                                                                                           '1m,2m,5m,15m,30m,60m,90m,1h,1d,5d,1wk,1mo,3mo. '
                                                                                           'Default is "1d".'}},
                                                'required': ['ticker', 'start_date', 'end_date'],
                                                'additionalProperties': False},
                                 'strict': False},
 'get_stock_info': {'type': 'function',
                    'name': 'get_stock_info',
                    'description': 'Get stock information for a given ticker symbol from yahoo finance. Include the '
                                   'following information:\n'
                                   '    Stock Price & Trading Info, Company Information, Financial Metrics, Earnings & '
                                   'Revenue, Margins & Returns, Dividends, Balance Sheet, Ownership, Analyst Coverage, '
                                   'Risk Metrics, Other.\n'
                                   '    \n'
                                   '    Args:\n'
                                   '        ticker: str\n'
                                   '            The ticker symbol of the stock to get information for, e.g. "AAPL"',
                    'parameters': {'type': 'object',
                                   'properties': {'ticker': {'type': 'string',
                                                             'description': 'The ticker symbol, e.g. "AAPL"'}},
                                   'required': ['ticker'],
                                   'additionalProperties': False},
                    'strict': False},
 'get_yahoo_finance_news': {'type': 'function',
                            'name': 'get_yahoo_finance_news',
                            'description': 'Get news for a given ticker symbol from yahoo finance.\n'
                                           '    \n'
                                           '    Args:\n'
                                           '        ticker: str\n'
                                           '            The ticker symbol of the stock to get news for, e.g. "AAPL"',
                            'parameters': {'type': 'object',
                                           'properties': {'ticker': {'type': 'string',
                                                                     'description': 'The ticker symbol, e.g. "AAPL"'}},
                                           'required': ['ticker'],
                                           'additionalProperties': False},
                            'strict': False},
 'get_stock_actions': {'type': 'function',
                       'name': 'get_stock_actions',
                       'description': 'Get stock dividends and stock splits for a given ticker symbol from yahoo '
                                      'finance.\n'
                                      '    \n'
                                      '    Args:\n'
                                      '        ticker: str\n'
                                      '            The ticker symbol of the stock to get stock actions for, e.g. '
                                      '"AAPL"',
                       'parameters': {'type': 'object',
                                      'properties': {'ticker': {'type': 'string',
                                                                'description': 'The ticker symbol, e.g. "AAPL"'}},
                                      'required': ['ticker'],
                                      'additionalProperties': False},
                       'strict': False},
 'get_financial_statement': {'type': 'function',
                             'name': 'get_financial_statement',
                             'description': 'Get financial statement for a given ticker symbol from yahoo finance. You '
                                            'can choose from the following financial statement types: income_stmt, '
                                            'quarterly_income_stmt, balance_sheet, quarterly_balance_sheet, cashflow, '
                                            'quarterly_cashflow.\n'
                                            '    \n'
                                            '    Args:\n'
                                            '        ticker: str\n'
                                            '            The ticker symbol of the stock to get financial statement '
                                            'for, e.g. "AAPL"\n'
                                            '        financial_type: str\n'
                                            '            The type of financial statement to get. You can choose from '
                                            'the following financial statement types: income_stmt, '
                                            'quarterly_income_stmt, balance_sheet, quarterly_balance_sheet, cashflow, '
                                            'quarterly_cashflow.',
                             'parameters': {'type': 'object',
                                            'properties': {'ticker': {'type': 'string',
                                                                      'description': 'The ticker symbol, e.g. "AAPL"'},
                                                           'financial_type': {'type': 'string',
                                                                              'description': 'The type of financial '
                                                                                             'statement to get.',
                                                                              'enum': ['income_stmt',
                                                                                       'quarterly_income_stmt',
                                                                                       'balance_sheet',
                                                                                       'quarterly_balance_sheet',
                                                                                       'cashflow',
                                                                                       'quarterly_cashflow']}},
                                            'required': ['ticker', 'financial_type'],
                                            'additionalProperties': False},
                             'strict': False},
 'get_holder_info': {'type': 'function',
                     'name': 'get_holder_info',
                     'description': 'Get holder information for a given ticker symbol from yahoo finance. You can '
                                    'choose from the following holder types: major_holders, institutional_holders, '
                                    'mutualfund_holders, insider_transactions, insider_purchases, '
                                    'insider_roster_holders.\n'
                                    '    \n'
                                    '    Args:\n'
                                    '        ticker: str\n'
                                    '            The ticker symbol of the stock to get holder information for, e.g. '
                                    '"AAPL"\n'
                                    '        holder_type: str\n'
                                    '            The type of holder information to get. You can choose from the '
                                    'following holder types: major_holders, institutional_holders, mutualfund_holders, '
                                    'insider_transactions, insider_purchases, insider_roster_holders.',
                     'parameters': {'type': 'object',
                                    'properties': {'ticker': {'type': 'string',
                                                              'description': 'The ticker symbol, e.g. "AAPL"'},
                                                   'holder_type': {'type': 'string',
                                                                   'description': 'The type of holder information to '
                                                                                  'get.',
                                                                   'enum': ['major_holders',
                                                                            'institutional_holders',
                                                                            'mutualfund_holders',
                                                                            'insider_transactions',
                                                                            'insider_purchases',
                                                                            'insider_roster_holders']}},
                                    'required': ['ticker', 'holder_type'],
                                    'additionalProperties': False},
                     'strict': False},
 'get_option_expiration_dates': {'type': 'function',
                                 'name': 'get_option_expiration_dates',
                                 'description': 'Fetch the available options expiration dates for a given ticker '
                                                'symbol.\n'
                                                '    \n'
                                                '    Args:\n'
                                                '        ticker: str\n'
                                                '            The ticker symbol of the stock to get option expiration '
                                                'dates for, e.g. "AAPL"',
                                 'parameters': {'type': 'object',
                                                'properties': {'ticker': {'type': 'string',
                                                                          'description': 'The ticker symbol, e.g. '
                                                                                         '"AAPL"'}},
                                                'required': ['ticker'],
                                                'additionalProperties': False},
                                 'strict': False},
 'get_option_chain': {'type': 'function',
                      'name': 'get_option_chain',
                      'description': 'Fetch the option chain for a given ticker symbol, expiration date, and option '
                                     'type.\n'
                                     '    \n'
                                     '    Args:\n'
                                     '        ticker: str\n'
                                     '            The ticker symbol of the stock to get option chain for, e.g. "AAPL"\n'
                                     '        expiration_date: str\n'
                                     "            The expiration date for the options chain (format: 'YYYY-MM-DD')\n"
                                     '        option_type: str\n'
                                     "            The type of option to fetch ('calls' or 'puts')",
                      'parameters': {'type': 'object',
                                     'properties': {'ticker': {'type': 'string',
                                                               'description': 'The ticker symbol, e.g. "AAPL"'},
                                                    'expiration_date': {'type': 'string',
                                                                        'description': 'The expiration date, format '
                                                                                       'YYYY-MM-DD'},
                                                    'option_type': {'type': 'string',
                                                                    'description': 'The type of option to fetch.',
                                                                    'enum': ['calls', 'puts']}},
                                     'required': ['ticker', 'expiration_date', 'option_type'],
                                     'additionalProperties': False},
                      'strict': False},
 'get_recommendations': {'type': 'function',
                         'name': 'get_recommendations',
                         'description': 'Get recommendations or upgrades/downgrades for a given ticker symbol from '
                                        'yahoo finance. You can also specify the number of months back to get '
                                        'upgrades/downgrades for, default is 12.\n'
                                        '    \n'
                                        '    Args:\n'
                                        '        ticker: str\n'
                                        '            The ticker symbol of the stock to get recommendations for, e.g. '
                                        '"AAPL"\n'
                                        '        recommendation_type: str\n'
                                        '            The type of recommendation to get. You can choose from the '
                                        'following recommendation types: recommendations, upgrades_downgrades.\n'
                                        '        months_back: int\n'
                                        '            The number of months back to get upgrades/downgrades for, default '
                                        'is 12.',
                         'parameters': {'type': 'object',
                                        'properties': {'ticker': {'type': 'string',
                                                                  'description': 'The ticker symbol, e.g. "AAPL"'},
                                                       'recommendation_type': {'type': 'string',
                                                                               'description': 'The type of '
                                                                                              'recommendation to get.',
                                                                               'enum': ['recommendations',
                                                                                        'upgrades_downgrades']},
                                                       'months_back': {'type': 'integer',
                                                                       'description': 'The number of months back to '
                                                                                      'get upgrades/downgrades for, '
                                                                                      'default is 12.'}},
                                        'required': ['ticker', 'recommendation_type'],
                                        'additionalProperties': False},
                         'strict': False}}

CALCULATOR_TOOLS = {'calculate': {'type': 'function',
               'name': 'calculate',
               'description': 'Evaluate an expression using arithmetic and Python math names.\n'
                              '\n'
                              '    Supports +, -, *, /, //, %, **, unary -, parentheses, and ^, ×, ÷ aliases.\n'
                              '    Use bare math functions and constants, such as sin(pi/2), sqrt(16), or log(e).\n'
                              "    Names outside Python's math module, including min and Rational, are not supported.",
               'parameters': {'type': 'object',
                              'properties': {'expression': {'type': 'string',
                                                            'description': 'The expression to evaluate.'}},
                              'required': ['expression'],
                              'additionalProperties': False},
               'strict': False}}


SERVER_TOOLS: dict[str, dict[str, dict[str, Any]]] = {
    "yfinance": YFINANCE_TOOLS,
    "calculator": CALCULATOR_TOOLS,
}


def tools_for_servers(servers: list[Any]) -> list[dict[str, Any]]:
    """The function tools of the named MCP servers, in the server order the task gives them."""
    tools: list[dict[str, Any]] = []
    for server in servers:
        name = server.get("name") if isinstance(server, dict) else server
        if name not in SERVER_TOOLS:
            raise ValueError(f"no tool schemas for MCP server {name!r}")
        for tool in SERVER_TOOLS[name].values():
            if tool not in tools:
                tools.append(tool)
    return tools
