"""Synthetic SQLite teaching example. No real customer data or external services."""
from dataclasses import dataclass
import sqlite3

MAX_AMOUNT = 100_000
CURRENCIES = {"USD", "EUR"}

@dataclass(frozen=True)
class Actor:
    # A trusted actor context in this lab; production must authenticate it.
    tenant: str

@dataclass(frozen=True)
class Order:
    tenant: str
    amount_cents: int
    currency: str

def authorize(actor: Actor, order: Order):
    if actor.tenant != order.tenant:
        raise PermissionError("Tenant mismatch")

def validate_payload(order: Order):
    if type(order.amount_cents) is not int or not 1 <= order.amount_cents <= MAX_AMOUNT:
        raise ValueError("Invalid amount")
    if order.currency not in CURRENCIES:
        raise ValueError("Invalid currency")

def connect(constraints=False):
    db = sqlite3.connect(":memory:")
    checks = ("CHECK(typeof(amount_cents)='integer' AND "
              "amount_cents BETWEEN 1 AND 100000)" if constraints else "")
    currency_check = "CHECK(currency IN ('USD','EUR'))" if constraints else ""
    db.execute(f"""CREATE TABLE orders (
      tenant TEXT NOT NULL,
      amount_cents INTEGER NOT NULL {checks},
      currency TEXT NOT NULL {currency_check}
    )""")
    return db

class ScatteredWrites:
    """Intentionally flawed version. The three routes write independently."""
    def __init__(self, db):
        self.db = db

    def http(self, actor, order):
        authorize(actor, order)
        validate_payload(order)
        with self.db:
            self.db.execute("INSERT INTO orders VALUES (?, ?, ?)",
                            (order.tenant, order.amount_cents, order.currency))

    def batch_import(self, actor, order):
        # Deliberate teaching defect: permission check omitted.
        validate_payload(order)
        with self.db:
            self.db.execute("INSERT INTO orders VALUES (?, ?, ?)",
                            (order.tenant, order.amount_cents, order.currency))

    def retry(self, actor, order):
        # Deliberate teaching defect: payload validation omitted.
        authorize(actor, order)
        with self.db:
            self.db.execute("INSERT INTO orders VALUES (?, ?, ?)",
                            (order.tenant, order.amount_cents, order.currency))

class OrderWriter:
    """One logical write boundary for all supported entry points."""
    def __init__(self, db):
        self._db = db

    def write(self, actor: Actor, order: Order):
        authorize(actor, order)
        validate_payload(order)
        with self._db:
            self._db.execute("INSERT INTO orders VALUES (?, ?, ?)",
                             (order.tenant, order.amount_cents, order.currency))

    def http(self, actor, order):
        self.write(actor, order)

    def batch_import(self, actor, order):
        self.write(actor, order)

    def retry(self, actor, order):
        self.write(actor, order)
